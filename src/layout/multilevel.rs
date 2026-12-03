//! The multilevel force layout: the force model of `forces` run on a ladder of ever coarser
//! graphs, each one's layout the start of the next finer one's.
//!
//! - **Coarsening:** each level's nodes are matched in pairs by heavy-edge matching. In a seeded
//!   random order, each free node takes the free neighbor with the most edges to it for their
//!   masses. The nodes left over are then paired with others whose heaviest neighbor is theirs
//!   (two-hop matching, which coarsens a star), and those with no neighbor with each other. A
//!   pair is one node of the next level, of their masses summed. Its edges are the pair's, and
//!   edges that meet are merged into one, their weights summed. Coarsening stops at `COARSEST`
//!   nodes, or when a level would be barely smaller than the last (`SHRINK`).
//! - **Coarse forces:** a coarse node pushes as the nodes it stands for would, an edge's weight
//!   counts toward its ends' degrees and strength, and its length grows with the square roots of
//!   its ends' masses, as the side of the patch they would cover does (see
//!   `Simulation::weighted`). A node's collision radius covers its nodes' area.
//! - **The run:** the coarsest level is laid out from scratch, from a random disc at alpha 1 at
//!   the viewer's pace. If it is small enough for its stress to be worked out (`STARTS_UP_TO`),
//!   it is laid out from `STARTS` starts and the one of least stress kept, as a fold there would
//!   last to the finest level. Each finer level starts with each pair either side of its
//!   parent's position, about their center of mass, the two apart along the pull of their own
//!   neighbors, and is refined warm: from the heat `warm`, cooling to settled in `ticks` ticks.
//!   The finest level is the graph as given, under the viewer's forces.
//! - **Links across threads:** every level runs its links force across threads
//!   (`Simulation::gather`), each node's pulls from where the nodes were before the tick, where
//!   the viewer moves the nodes of one edge after another. The balance it settles to is the same.
//! - Nodes of different groups are never matched, so that the cluster force holds at every
//!   level, nor are fixed nodes, which are pinned at every level.
//! - Anchors (`anchored_layout`) pull each coarse node as the mean of its nodes' pulls, by mass.
//!
//! A run is the same for a seed whatever the number of threads.

use super::forces::{forces_from, Forces, Simulation, ALPHA_MIN};
use crate::graph::Graph;
use crate::utils::Seed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;

/// Coarsening stops at this many nodes
const COARSEST: usize = 40;
/// Or when a level would keep more than this share of the last one's nodes
const SHRINK: f64 = 0.95;
/// The coarsest level is laid out from this many starts, the one of least stress kept, if it
/// has up to `STARTS_UP_TO` nodes
const STARTS: usize = 8;
const STARTS_UP_TO: usize = 200;
/// A finer level of up to this many nodes cools in at least `SMALL_TICKS` ticks, as it costs
/// little and it is where the shape of the whole is settled
const SMALL: usize = 1000;
const SMALL_TICKS: usize = 300;
/// No node
const NONE: u32 = u32::MAX;

/// How a layout runs
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Whether to coarsen; without, the graph is laid out from scratch at the finest level
    pub levels: bool,
    /// The heat that each finer level is refined from
    pub warm: f64,
    /// The ticks in which each finer level cools from `warm` to settled
    pub ticks: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            levels: true,
            warm: 0.3,
            ticks: 50,
        }
    }
}

/// A layout: each node's position, and the number of nodes at each level, the finest first
pub struct Layout<const D: usize> {
    pub pos: Vec<[f64; D]>,
    pub sizes: Vec<usize>,
}

/// A level of the ladder: its nodes' masses, areas (their radii squared, summed), groups and
/// whether they are fixed, and its edges, each pair of nodes once (`src` < `tgt`), with the
/// number of the finest level's edges that each stands for
struct Level {
    mass: Vec<f64>,
    area: Vec<f64>,
    group: Vec<u32>,
    fixed: Vec<bool>,
    src: Vec<u32>,
    tgt: Vec<u32>,
    weight: Vec<u32>,
}

impl Level {
    fn len(&self) -> usize {
        self.mass.len()
    }
}

/// The edges `(a, b, weight)` but self-loops, each pair of nodes once with their weights summed,
/// ordered by their ends
fn merged(edges: impl ParallelIterator<Item = (u32, u32, u32)>) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut keyed: Vec<(u64, u32)> = edges
        .filter(|&(a, b, _)| a != b)
        .map(|(a, b, w)| ((u64::from(a.min(b)) << 32) | u64::from(a.max(b)), w))
        .collect();
    // The weights are whole, so the sums don't depend on the order within a run
    keyed.par_sort_unstable_by_key(|&(key, _)| key);
    let (mut src, mut tgt, mut weight) = (Vec::new(), Vec::new(), Vec::<u32>::new());
    let mut last = None;
    for (key, w) in keyed {
        if last == Some(key) {
            *weight.last_mut().expect("a run's first edge") += w;
        } else {
            src.push((key >> 32) as u32);
            tgt.push(key as u32);
            weight.push(w);
            last = Some(key);
        }
    }
    (src, tgt, weight)
}

/// Each node's neighbors and the weights of the edges to them, by node: the offsets of each
/// node's run, then the runs
fn adjacency(level: &Level) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
    let n = level.len();
    let mut offsets = vec![0; n + 1];
    for (&s, &t) in level.src.iter().zip(&level.tgt) {
        offsets[s as usize + 1] += 1;
        offsets[t as usize + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut at = offsets.clone();
    let mut nbr = vec![0; offsets[n]];
    let mut wt = vec![0; offsets[n]];
    for ((&s, &t), &w) in level.src.iter().zip(&level.tgt).zip(&level.weight) {
        for (a, b) in [(s, t), (t, s)] {
            let k = &mut at[a as usize];
            nbr[*k] = b;
            wt[*k] = w;
            *k += 1;
        }
    }
    (offsets, nbr, wt)
}

/// The next coarser level, and each node's node in it
fn coarsen(level: &Level, rng: &mut ChaCha8Rng) -> (Level, Vec<u32>) {
    let n = level.len();
    let (offsets, nbr, wt) = adjacency(level);
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.shuffle(rng);

    // Heavy-edge matching: the free neighbor of the most weight for the two masses, of the
    // lesser index in a tie
    let mut mate = vec![NONE; n];
    let free = |v: usize, u: usize, mate: &[u32]| {
        mate[v] == NONE && !level.fixed[v] && level.group[v] == level.group[u]
    };
    for &u in &order {
        let u = u as usize;
        if mate[u] != NONE || level.fixed[u] {
            continue;
        }
        let (mut best, mut score) = (NONE, 0.0);
        for k in offsets[u]..offsets[u + 1] {
            let v = nbr[k] as usize;
            if !free(v, u, &mate) {
                continue;
            }
            let s = f64::from(wt[k]) / (level.mass[u] * level.mass[v]);
            if s > score || (s == score && (v as u32) < best) {
                (best, score) = (v as u32, s);
            }
        }
        if best != NONE {
            mate[u] = best;
            mate[best as usize] = u as u32;
        }
    }

    // Two-hop matching: those left, paired by their heaviest neighbor (each other, with none)
    // within their group, in the order of the matching
    let mut rank = vec![0; n];
    for (k, &u) in order.iter().enumerate() {
        rank[u as usize] = k as u32;
    }
    let mut left: Vec<(u32, u32, u32, u32)> = (0..n)
        .filter(|&u| mate[u] == NONE && !level.fixed[u])
        .map(|u| {
            let (mut key, mut heaviest) = (NONE, 0);
            for k in offsets[u]..offsets[u + 1] {
                if wt[k] > heaviest || (wt[k] == heaviest && nbr[k] < key) {
                    (key, heaviest) = (nbr[k], wt[k]);
                }
            }
            (level.group[u], key, rank[u], u as u32)
        })
        .collect();
    left.sort_unstable();
    let mut k = 0;
    while k + 1 < left.len() {
        let (a, b) = (left[k], left[k + 1]);
        if (a.0, a.1) == (b.0, b.1) {
            mate[a.3 as usize] = b.3;
            mate[b.3 as usize] = a.3;
            k += 2;
        } else {
            k += 1;
        }
    }

    // The coarse nodes, numbered in the order of their first nodes
    let mut parent = vec![NONE; n];
    let mut coarse = Level {
        mass: Vec::new(),
        area: Vec::new(),
        group: Vec::new(),
        fixed: Vec::new(),
        src: Vec::new(),
        tgt: Vec::new(),
        weight: Vec::new(),
    };
    for u in 0..n {
        if parent[u] != NONE {
            continue;
        }
        let c = coarse.len() as u32;
        parent[u] = c;
        let (mut mass, mut area) = (level.mass[u], level.area[u]);
        if mate[u] != NONE {
            let v = mate[u] as usize;
            parent[v] = c;
            mass += level.mass[v];
            area += level.area[v];
        }
        coarse.mass.push(mass);
        coarse.area.push(area);
        coarse.group.push(level.group[u]);
        coarse.fixed.push(level.fixed[u]);
    }
    (coarse.src, coarse.tgt, coarse.weight) = merged(
        level
            .src
            .par_iter()
            .zip(&level.tgt)
            .zip(&level.weight)
            .map(|((&s, &t), &w)| (parent[s as usize], parent[t as usize], w)),
    );
    (coarse, parent)
}

/// A direction at random, uniformly
pub(crate) fn direction<const D: usize>(rng: &mut ChaCha8Rng) -> [f64; D] {
    loop {
        let mut u = [0.0_f64; D];
        let mut l = 0.0_f64;
        for x in u.iter_mut() {
            *x = rng.gen_range(-1.0..1.0);
            l += *x * *x;
        }
        if l > 1e-12 && l <= 1.0 {
            let l = l.sqrt();
            return u.map(|x| x / l);
        }
    }
}

/// A point at random in the ball about the origin that holds `count` nodes `spacing` apart on
/// average
fn in_ball<const D: usize>(rng: &mut ChaCha8Rng, count: f64, spacing: f64) -> [f64; D] {
    // The ball of volume count · spacing^D: π r² in 2D, 4/3 π r³ in 3D
    let unit = match D {
        1 => 2.0,
        2 => std::f64::consts::PI,
        _ => 4.0 / 3.0 * std::f64::consts::PI,
    };
    let r = spacing * (count / unit).powf(1.0 / D as f64);
    let at = r * rng.gen::<f64>().powf(1.0 / D as f64);
    direction::<D>(rng).map(|x| x * at)
}

/// The start of the level `finer` from the layout `pos` of the next coarser level `coarse`
/// (`parent` taking each node to its node there): each pair either side of its parent, about
/// their center of mass, as far apart as an edge between them would hold them, each toward where
/// its own neighbors' parents are (at random if that says nothing). The fixed nodes are where
/// `at` has them
fn split<const D: usize>(
    coarse: &Level,
    finer: &Level,
    parent: &[u32],
    pos: &[[f64; D]],
    at: &[Option<[f64; D]>],
    spacing: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<[f64; D]> {
    let mut toward = vec![[0.0; D]; finer.len()];
    for ((&s, &t), &w) in finer.src.iter().zip(&finer.tgt).zip(&finer.weight) {
        let (s, t) = (s as usize, t as usize);
        let (ps, pt) = (parent[s] as usize, parent[t] as usize);
        if ps == pt {
            continue;
        }
        let w = f64::from(w);
        for d in 0..D {
            let x = (pos[pt][d] - pos[ps][d]) * w;
            toward[s][d] += x;
            toward[t][d] -= x;
        }
    }
    let mut first = vec![NONE; coarse.len()];
    let mut second = vec![NONE; coarse.len()];
    for (u, &c) in parent.iter().enumerate() {
        let c = c as usize;
        if first[c] == NONE {
            first[c] = u as u32;
        } else {
            second[c] = u as u32;
        }
    }
    let mut next = vec![[0.0; D]; finer.len()];
    for c in 0..coarse.len() {
        let a = first[c] as usize;
        next[a] = pos[c];
        if second[c] == NONE {
            continue;
        }
        let b = second[c] as usize;
        let (ma, mb) = (finer.mass[a], finer.mass[b]);
        let apart = spacing * (ma.sqrt() + mb.sqrt()) / 2.0;
        let mut u = [0.0; D];
        for d in 0..D {
            u[d] = toward[a][d] - toward[b][d];
        }
        let l = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let u = if l > 1e-9 * spacing {
            u.map(|x| x / l)
        } else {
            direction::<D>(rng)
        };
        for d in 0..D {
            next[a][d] = pos[c][d] + u[d] * apart * mb / (ma + mb);
            next[b][d] = pos[c][d] - u[d] * apart * ma / (ma + mb);
        }
    }
    for (p, at) in next.iter_mut().zip(at) {
        if let Some(at) = at {
            *p = *at;
        }
    }
    next
}

/// The normalized stress of the layout `pos` of `level`: how far each pair of nodes' distance
/// is from the shortest path between them, each edge as long as its span, at the scale that
/// suits best. Pairs of no path between them are left out
fn stress<const D: usize>(level: &Level, pos: &[[f64; D]]) -> f64 {
    let n = level.len();
    let mut path = vec![f64::INFINITY; n * n];
    for i in 0..n {
        path[i * n + i] = 0.0;
    }
    for (&s, &t) in level.src.iter().zip(&level.tgt) {
        let (s, t) = (s as usize, t as usize);
        let span = (level.mass[s].sqrt() + level.mass[t].sqrt()) / 2.0;
        path[s * n + t] = path[s * n + t].min(span);
        path[t * n + s] = path[s * n + t];
    }
    for k in 0..n {
        for i in 0..n {
            let ik = path[i * n + k];
            if ik.is_infinite() {
                continue;
            }
            for j in 0..n {
                let through = ik + path[k * n + j];
                if through < path[i * n + j] {
                    path[i * n + j] = through;
                }
            }
        }
    }
    // With r = x / d, the best scale is Σr / Σr², and the stress the mean of (scale · r - 1)²
    let mut r = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let d = path[i * n + j];
            if d.is_finite() {
                let x = (0..D)
                    .map(|k| (pos[i][k] - pos[j][k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                r.push(x / d);
            }
        }
    }
    let scale = r.iter().sum::<f64>() / r.iter().map(|r| r * r).sum::<f64>();
    if r.is_empty() || !scale.is_finite() {
        return 0.0;
    }
    r.iter().map(|r| (scale * r - 1.0).powi(2)).sum::<f64>() / r.len() as f64
}

/// Runs `sim` until it settles
fn settle<const D: usize>(sim: &mut Simulation<D>) {
    while !sim.step(1000) {}
}

/// The layout of the `n` nodes joined by the edges from `src` to `tgt`, of radii `radius` (in
/// the simulation's units), in the groups of `cluster`, with the nodes of `pins` fixed where
/// they are pinned. The nodes of `start` start where it has them; with any, the graph is laid
/// out at the finest level alone, from alpha 1, the others starting at random
#[allow(clippy::too_many_arguments)]
pub fn layout<const D: usize>(
    n: usize,
    src: &[u32],
    tgt: &[u32],
    radius: &[f64],
    cluster: Option<(Vec<u32>, usize)>,
    pins: &[(usize, [f64; D])],
    start: &[(usize, [f64; D])],
    forces: Forces,
    seed: Option<u64>,
    options: Options,
) -> Layout<D> {
    anchored_layout(
        n, src, tgt, radius, cluster, pins, start, None, forces, seed, options,
    )
}

/// As `layout`, with each node pulled toward anchors at the layout's rim by `anchors`: its
/// share of its links to them, the sum of their directions, and the strength of the pull (see
/// `Simulation::anchor`)
#[allow(clippy::too_many_arguments)]
pub fn anchored_layout<const D: usize>(
    n: usize,
    src: &[u32],
    tgt: &[u32],
    radius: &[f64],
    cluster: Option<(Vec<u32>, usize)>,
    pins: &[(usize, [f64; D])],
    start: &[(usize, [f64; D])],
    anchors: Option<(&[f64], &[[f64; D]], f64)>,
    forces: Forces,
    seed: Option<u64>,
    options: Options,
) -> Layout<D> {
    let mut rng = match seed {
        Some(seed) => ChaCha8Rng::seed_from_u64(seed),
        None => ChaCha8Rng::from_entropy(),
    };
    let spacing = forces.link_distance;
    let groups = cluster.as_ref().map_or(0, |c| c.1);
    let pinned = |sim: &mut Simulation<D>, pins: &[(usize, [f64; D])]| {
        for &(i, at) in pins {
            sim.pin(i, Some(at));
        }
    };

    // The ladder, finest first, with each level's nodes' parents
    let mut ladder = vec![Level {
        mass: vec![1.0; n],
        area: radius.iter().map(|r| r * r).collect(),
        group: cluster.as_ref().map_or_else(|| vec![0; n], |c| c.0.clone()),
        fixed: vec![false; n],
        src: Vec::new(),
        tgt: Vec::new(),
        weight: Vec::new(),
    }];
    for &(i, _) in pins {
        ladder[0].fixed[i] = true;
    }
    let mut parents: Vec<Vec<u32>> = Vec::new();
    let levels = options.levels && start.is_empty();
    if levels {
        let finest = &mut ladder[0];
        (finest.src, finest.tgt, finest.weight) =
            merged(src.par_iter().zip(tgt).map(|(&s, &t)| (s, t, 1)));
        loop {
            let last = ladder.last().expect("the finest level");
            if last.len() <= COARSEST {
                break;
            }
            let (coarse, parent) = coarsen(last, &mut rng);
            if coarse.len() as f64 > SHRINK * last.len() as f64 {
                break;
            }
            ladder.push(coarse);
            parents.push(parent);
        }
    }
    let sizes = ladder.iter().map(Level::len).collect();

    // Each level's anchors: a coarse node's pull is the mean of its nodes', by mass
    let mut level_anchors: Vec<(Vec<f64>, Vec<[f64; D]>)> = Vec::new();
    if let Some((share, toward, _)) = anchors {
        level_anchors.push((share.to_vec(), toward.to_vec()));
        for (l, parent) in parents.iter().enumerate() {
            let (fine, coarse) = (&ladder[l], &ladder[l + 1]);
            let (last_share, last_toward) = level_anchors.last().expect("the finest level's");
            let mut share = vec![0.0; coarse.len()];
            let mut toward = vec![[0.0; D]; coarse.len()];
            for (i, &c) in parent.iter().enumerate() {
                let c = c as usize;
                let m = fine.mass[i] / coarse.mass[c];
                share[c] += last_share[i] * m;
                for d in 0..D {
                    toward[c][d] += last_toward[i][d] * m;
                }
            }
            level_anchors.push((share, toward));
        }
    }

    // Each level's pins
    let mut level_pins = vec![pins.to_vec()];
    for parent in &parents {
        let last = level_pins.last().expect("the finest level's pins");
        let next = last
            .iter()
            .map(|&(i, at)| (parent[i] as usize, at))
            .collect();
        level_pins.push(next);
    }

    // The coarsest level from scratch
    let top = ladder.len() - 1;
    let fixed_at = |l: usize| {
        let mut at = vec![None; ladder[l].len()];
        for &(i, p) in &level_pins[l] {
            at[i] = Some(p);
        }
        at
    };
    let simulation = |l: usize, pos: Vec<[f64; D]>, alpha: f64| {
        let level = &ladder[l];
        let cluster = (groups > 0).then(|| (level.group.clone(), groups));
        let mut sim = if l == 0 {
            let edges = src.iter().zip(tgt).map(|(&s, &t)| (s as usize, t as usize));
            Simulation::new(pos, radius.to_vec(), edges, cluster, forces, alpha)
        } else {
            let edges =
                level
                    .src
                    .iter()
                    .zip(&level.tgt)
                    .zip(&level.weight)
                    .map(|((&s, &t), &w)| {
                        let span =
                            (level.mass[s as usize].sqrt() + level.mass[t as usize].sqrt()) / 2.0;
                        (s as usize, t as usize, f64::from(w), span)
                    });
            let radius = level.area.iter().map(|a| a.sqrt()).collect();
            let mass = Some(level.mass.clone());
            Simulation::weighted(pos, radius, edges, mass, cluster, forces, alpha)
        };
        pinned(&mut sim, &level_pins[l]);
        if let (Some((share, toward)), Some((_, _, strength))) = (level_anchors.get(l), anchors) {
            sim.anchor(share.clone(), toward.clone(), strength);
        }
        sim.gather(true);
        sim
    };
    // Without coarsening, the top is the finest level, which `start` is of
    let mut at = vec![None; ladder[top].len()];
    if top == 0 {
        for &(i, p) in start {
            at[i] = Some(p);
        }
    }
    for (at, pin) in at.iter_mut().zip(fixed_at(top)) {
        *at = pin.or(*at);
    }
    let start = |rng: &mut ChaCha8Rng| -> Vec<[f64; D]> {
        at.iter()
            .map(|p| p.unwrap_or_else(|| in_ball(rng, n as f64, spacing)))
            .collect()
    };
    // A coarsest level small enough for its stress to be worked out (the graph itself, if it
    // is that small) is laid out from several starts, the best kept, since a fold there would
    // last through the finer levels
    let starts = if levels && ladder[top].len() <= STARTS_UP_TO {
        STARTS
    } else {
        1
    };
    let mut best = (f64::INFINITY, Vec::new());
    for _ in 0..starts {
        let mut sim = simulation(top, start(&mut rng), 1.0);
        settle(&mut sim);
        let s = if starts > 1 {
            stress(&ladder[top], sim.positions())
        } else {
            0.0
        };
        if s < best.0 {
            best = (s, sim.positions().to_vec());
        }
    }
    let mut pos = best.1;
    for l in (0..top).rev() {
        let level = &ladder[l];
        let pos_l = split(
            &ladder[l + 1],
            level,
            &parents[l],
            &pos,
            &fixed_at(l),
            spacing,
            &mut rng,
        );
        let mut sim = simulation(l, pos_l, options.warm);
        if options.warm > ALPHA_MIN {
            let ticks = if level.len() <= SMALL {
                options.ticks.max(SMALL_TICKS)
            } else {
                options.ticks
            };
            sim.set_decay(1.0 - (ALPHA_MIN / options.warm).powf(1.0 / ticks.max(1) as f64));
        }
        settle(&mut sim);
        pos = sim.positions().to_vec();
    }
    Layout { pos, sizes }
}

/// The multilevel force layout of the `n` nodes joined by the edges from `src` to `tgt`, in
/// `dim` dimensions, with the viewer's `forces`, in the groups of `cluster` (each node's, 0 for
/// none, `groups` in all), the nodes of radii `radius` (one, or one a node). Without `levels`, it
/// is laid out from scratch at the finest level; with, each finer level is refined from the heat
/// `warm` in `ticks` ticks. The coordinates by axis, in the simulation's units, and the number of
/// nodes at each level
#[pyfunction]
#[pyo3(signature = (
    n, src, tgt, dim=2, seed=None, forces=None, cluster=None, groups=0, radius=None,
    levels=true, warm=0.3, ticks=50,
))]
#[allow(clippy::too_many_arguments)]
pub fn force_layout(
    py: Python<'_>,
    n: usize,
    src: Vec<usize>,
    tgt: Vec<usize>,
    dim: usize,
    seed: Option<Seed>,
    forces: Option<&Bound<'_, PyDict>>,
    cluster: Option<Vec<u32>>,
    groups: usize,
    radius: Option<Vec<f64>>,
    levels: bool,
    warm: f64,
    ticks: usize,
) -> PyResult<(Vec<Vec<f64>>, Vec<usize>)> {
    if src.len() != tgt.len() {
        return Err(PyValueError::new_err(format!(
            "src has {} ends and tgt {}",
            src.len(),
            tgt.len()
        )));
    }
    if n >= NONE as usize {
        return Err(PyValueError::new_err(format!("{n} nodes is too many")));
    }
    if let Some(&i) = src.iter().chain(&tgt).find(|&&i| i >= n) {
        return Err(PyValueError::new_err(format!(
            "an edge's end, {i}, is not one of the {n} nodes"
        )));
    }
    if let Some(c) = &cluster {
        if c.len() != n {
            return Err(PyValueError::new_err(format!(
                "cluster has {} groups for {n} nodes",
                c.len()
            )));
        }
        if let Some(&g) = c.iter().find(|&&g| g as usize > groups) {
            return Err(PyValueError::new_err(format!(
                "a node's group, {g}, is past the {groups} groups"
            )));
        }
    }
    let radius = match radius.as_deref() {
        None => vec![0.0; n],
        Some([r]) => vec![*r; n],
        Some(r) if r.len() == n => r.to_vec(),
        Some(r) => {
            return Err(PyValueError::new_err(format!(
                "radius has {} radii for {n} nodes; give one, or one a node",
                r.len()
            )))
        }
    };
    if !(warm.is_finite() && warm > 0.0 && warm <= 1.0) {
        return Err(PyValueError::new_err(format!(
            "warm must be in (0, 1], not {warm}"
        )));
    }
    let forces = forces_from(Forces::default(), forces)?;
    let seed = seed.map(u64::from);
    let src: Vec<u32> = src.into_iter().map(|i| i as u32).collect();
    let tgt: Vec<u32> = tgt.into_iter().map(|i| i as u32).collect();
    let cluster = cluster.map(|c| (c, groups));
    let options = Options {
        levels,
        warm,
        ticks,
    };
    fn columns<const D: usize>(pos: &[[f64; D]]) -> Vec<Vec<f64>> {
        (0..D).map(|d| pos.iter().map(|p| p[d]).collect()).collect()
    }
    py.allow_threads(|| match dim {
        2 => {
            let out = layout::<2>(
                n,
                &src,
                &tgt,
                &radius,
                cluster,
                &[],
                &[],
                forces,
                seed,
                options,
            );
            Ok((columns(&out.pos), out.sizes))
        }
        3 => {
            let out = layout::<3>(
                n,
                &src,
                &tgt,
                &radius,
                cluster,
                &[],
                &[],
                forces,
                seed,
                options,
            );
            Ok((columns(&out.pos), out.sizes))
        }
        _ => Err(PyValueError::new_err(format!(
            "dim must be 2 or 3, not {dim}"
        ))),
    })
}

/// One radius for every node, or each node's
#[derive(FromPyObject)]
pub enum Radii {
    One(f64),
    Each(HashMap<u64, f64>),
}

/// Positions in their own units taken into the simulation's, as the viewer takes the scene's:
/// about the center of their box, by 10 over their mean spacing (the box's size, over the
/// axes it spans, shared among them)
struct Units<const D: usize> {
    origin: [f64; D],
    scale: f64,
}

impl<const D: usize> Units<D> {
    fn of(points: &[[f64; D]]) -> Self {
        if points.is_empty() {
            return Self {
                origin: [0.0; D],
                scale: 1.0,
            };
        }
        let mut lo = [f64::INFINITY; D];
        let mut hi = [f64::NEG_INFINITY; D];
        for p in points {
            for d in 0..D {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let mut origin = [0.0; D];
        let (mut size, mut axes) = (1.0, 0);
        for d in 0..D {
            origin[d] = (lo[d] + hi[d]) / 2.0;
            if hi[d] > lo[d] {
                size *= hi[d] - lo[d];
                axes += 1;
            }
        }
        let spacing = if axes > 0 {
            (size / points.len() as f64).powf(1.0 / f64::from(axes))
        } else {
            0.0
        };
        let scale = if spacing > 0.0 && spacing.is_finite() {
            10.0 / spacing
        } else {
            1.0
        };
        Self { origin, scale }
    }

    fn to_sim(&self, p: [f64; D]) -> [f64; D] {
        let mut q = p;
        for d in 0..D {
            q[d] = (p[d] - self.origin[d]) * self.scale;
        }
        q
    }

    fn to_own(&self, p: [f64; D]) -> [f64; D] {
        let mut q = p;
        for d in 0..D {
            q[d] = p[d] / self.scale + self.origin[d];
        }
        q
    }
}

/// `layout` of the nodes `initial` starts (`None` for at random) and `fixed` pins, these in
/// their own units, and the radii in them too. The coordinates by axis, in the same units
#[allow(clippy::too_many_arguments)]
fn layout_in_units<const D: usize>(
    src: &[u32],
    tgt: &[u32],
    radius: &[f64],
    cluster: Option<(Vec<u32>, usize)>,
    initial: &[Option<Vec<f64>>],
    fixed: &[bool],
    forces: Forces,
    seed: Option<u64>,
) -> Vec<Vec<f64>> {
    let given: Vec<(usize, [f64; D])> = initial
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            p.as_ref().map(|p| {
                let mut q = [0.0; D];
                q.copy_from_slice(p);
                (i, q)
            })
        })
        .collect();
    let points: Vec<[f64; D]> = given.iter().map(|&(_, p)| p).collect();
    let units = Units::of(&points);
    let start: Vec<(usize, [f64; D])> = given.iter().map(|&(i, p)| (i, units.to_sim(p))).collect();
    let pins: Vec<(usize, [f64; D])> = start.iter().copied().filter(|&(i, _)| fixed[i]).collect();
    let radius: Vec<f64> = radius.iter().map(|r| r * units.scale).collect();
    let out = layout::<D>(
        initial.len(),
        src,
        tgt,
        &radius,
        cluster,
        &pins,
        &start,
        forces,
        seed,
        Options::default(),
    );
    let pos: Vec<[f64; D]> = out.pos.into_iter().map(|p| units.to_own(p)).collect();
    // A pinned node is where it was given, not where the units' round trip puts it
    let mut cols: Vec<Vec<f64>> = (0..D).map(|d| pos.iter().map(|p| p[d]).collect()).collect();
    for &(i, p) in &given {
        if fixed[i] {
            for d in 0..D {
                cols[d][i] = p[d];
            }
        }
    }
    cols
}

/// The multilevel force layout of `graph` (`Graph.layout_force()`), in `dim` dimensions, with
/// the viewer's `forces`, in the groups of `cluster` (a node's of 1 to `groups`; those left out
/// are of none), the nodes of radii `radius` (0 where not given). The nodes of `initial` start
/// where it has them and the nodes of `fixed` stay there; with any, the layout runs at the
/// finest level alone (see `layout`). The positions and radii are then in `initial`'s units,
/// taken into the simulation's as the viewer takes the scene's (see `Units`), and the result is
/// given back in them; without, all is in the simulation's units. Edge direction is ignored.
/// The node IDs in order, and their coordinates by axis
#[pyfunction]
#[pyo3(signature = (
    graph, dim=2, seed=None, forces=None, cluster=None, groups=0, radius=None, initial=None,
    fixed=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn graph_force_layout(
    py: Python<'_>,
    graph: &Graph,
    dim: usize,
    seed: Option<Seed>,
    forces: Option<&Bound<'_, PyDict>>,
    cluster: Option<HashMap<u64, u32>>,
    groups: usize,
    radius: Option<Radii>,
    initial: Option<HashMap<u64, Vec<f64>>>,
    fixed: Option<Vec<u64>>,
) -> PyResult<(Vec<u64>, Vec<Vec<f64>>)> {
    let err = |msg: String| PyValueError::new_err(msg);
    if dim != 2 && dim != 3 {
        return Err(err(format!("dim must be 2 or 3, not {dim}")));
    }
    let forces = forces_from(Forces::default(), forces)?;
    let mut ids = graph.get_node_ids();
    ids.sort_unstable();
    let n = ids.len();
    if n >= NONE as usize {
        return Err(err(format!("{n} nodes is too many")));
    }
    let idx: FxHashMap<u64, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let index = |id: u64, what: &str| {
        idx.get(&id)
            .copied()
            .ok_or_else(|| err(format!("{what} node {id} not found")))
    };
    let (src, tgt): (Vec<u32>, Vec<u32>) = graph
        .get_edges_internal()
        .iter()
        .map(|e| (idx[&e.source] as u32, idx[&e.target] as u32))
        .unzip();

    let cluster = match cluster {
        None => None,
        Some(m) => {
            let mut c = vec![0; n];
            for (id, g) in m {
                if g as usize > groups {
                    return Err(err(format!(
                        "node {id}'s group, {g}, is past the {groups} groups"
                    )));
                }
                c[index(id, "Cluster")?] = g;
            }
            Some((c, groups))
        }
    };
    let radius = match radius {
        None => vec![0.0; n],
        Some(Radii::One(r)) => vec![r; n],
        Some(Radii::Each(m)) => {
            let mut r = vec![0.0; n];
            for (id, x) in m {
                r[index(id, "Radius")?] = x;
            }
            r
        }
    };
    if let Some(r) = radius.iter().find(|r| !(r.is_finite() && **r >= 0.0)) {
        return Err(err(format!(
            "radii must be finite, non-negative numbers, not {r}"
        )));
    }
    let mut start: Vec<Option<Vec<f64>>> = vec![None; n];
    for (id, p) in initial.into_iter().flatten() {
        if p.len() != dim || p.iter().any(|x| !x.is_finite()) {
            return Err(err(format!(
                "node {id}'s initial position must be {dim} finite numbers, not {p:?}"
            )));
        }
        start[index(id, "Initial")?] = Some(p);
    }
    let mut pinned = vec![false; n];
    for id in fixed.into_iter().flatten() {
        let i = index(id, "Fixed")?;
        if start[i].is_none() {
            return Err(err(format!("Fixed node {id} has no initial position")));
        }
        pinned[i] = true;
    }

    if n == 0 {
        return Ok((ids, vec![Vec::new(); dim]));
    }
    let seed = seed.map(u64::from);
    let cols = py.allow_threads(|| {
        if dim == 2 {
            layout_in_units::<2>(&src, &tgt, &radius, cluster, &start, &pinned, forces, seed)
        } else {
            layout_in_units::<3>(&src, &tgt, &radius, cluster, &start, &pinned, forces, seed)
        }
    });
    Ok((ids, cols))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(3)
    }

    /// The finest level of `n` nodes and the edges `edges`
    fn finest(n: usize, edges: &[(u32, u32)]) -> Level {
        let (src, tgt, weight) = merged(edges.par_iter().map(|&(s, t)| (s, t, 1)));
        Level {
            mass: vec![1.0; n],
            area: vec![1.0; n],
            group: vec![0; n],
            fixed: vec![false; n],
            src,
            tgt,
            weight,
        }
    }

    fn random_edges(n: usize, m: usize, seed: u64) -> Vec<(u32, u32)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..m)
            .map(|_| (rng.gen_range(0..n as u32), rng.gen_range(0..n as u32)))
            .collect()
    }

    /// A level's masses and weights add up to the finer one's, and its nodes are pairs or
    /// singletons
    fn check(fine: &Level, coarse: &Level, parent: &[u32]) {
        let mut count = vec![0; coarse.len()];
        let mut mass = vec![0.0; coarse.len()];
        for (u, &c) in parent.iter().enumerate() {
            count[c as usize] += 1;
            mass[c as usize] += fine.mass[u];
            assert_eq!(fine.group[u], coarse.group[c as usize]);
        }
        assert!(count.iter().all(|&k| k == 1 || k == 2));
        assert_eq!(mass, coarse.mass);
        let inside: u32 = (0..fine.src.len())
            .filter(|&j| parent[fine.src[j] as usize] == parent[fine.tgt[j] as usize])
            .map(|j| fine.weight[j])
            .sum();
        let total = |l: &Level| l.weight.iter().sum::<u32>();
        assert_eq!(total(coarse) + inside, total(fine));
        assert!(coarse.src.iter().zip(&coarse.tgt).all(|(s, t)| s < t));
    }

    #[test]
    fn merging_sums_the_weights_of_edges_that_meet_and_drops_self_loops() {
        let edges = [(0, 1, 1), (1, 0, 2), (2, 2, 5), (1, 2, 1), (0, 1, 1)];
        let (src, tgt, weight) = merged(edges.into_par_iter());
        assert_eq!((src, tgt, weight), (vec![0, 1], vec![1, 2], vec![4, 1]));
    }

    #[test]
    fn coarsening_about_halves_a_random_graph_a_star_and_isolated_nodes() {
        let star: Vec<(u32, u32)> = (1..1001).map(|i| (0, i)).collect();
        for (n, edges) in [
            (2000, random_edges(2000, 6000, 1)),
            (1001, star),
            (1000, Vec::new()),
        ] {
            let fine = finest(n, &edges);
            let (coarse, parent) = coarsen(&fine, &mut rng());
            check(&fine, &coarse, &parent);
            assert!(coarse.len() <= n * 6 / 10, "{n}: {}", coarse.len());
        }
    }

    #[test]
    fn coarsening_keeps_groups_and_fixed_nodes_apart() {
        let n = 1000;
        let mut fine = finest(n, &random_edges(n, 4000, 2));
        fine.group = (0..n as u32).map(|i| i % 3).collect();
        fine.fixed = (0..n).map(|i| i % 7 == 0).collect();
        let (coarse, parent) = coarsen(&fine, &mut rng());
        check(&fine, &coarse, &parent);
        for (u, &c) in parent.iter().enumerate() {
            let alone = parent.iter().filter(|&&p| p == c).count() == 1;
            assert!(!fine.fixed[u] || alone && coarse.fixed[c as usize]);
        }
        assert!(coarse.len() < n * 7 / 10);
    }

    #[test]
    fn unit_masses_weights_and_spans_change_no_bit() {
        let n = 3000;
        let edges = random_edges(n, 9000, 4);
        let mut r = rng();
        let pos: Vec<[f64; 2]> = (0..n).map(|_| in_ball(&mut r, n as f64, 10.0)).collect();
        let forces = Forces {
            collision: 0.5,
            ..Forces::default()
        };
        let plain = edges.iter().map(|&(s, t)| (s as usize, t as usize));
        let mut a = Simulation::new(pos.clone(), vec![3.0; n], plain, None, forces, 1.0);
        let unit = edges
            .iter()
            .map(|&(s, t)| (s as usize, t as usize, 1.0, 1.0));
        let mass = Some(vec![1.0; n]);
        let mut b = Simulation::weighted(pos, vec![3.0; n], unit, mass, None, forces, 1.0);
        a.step(60);
        b.step(60);
        assert_eq!(a.positions(), b.positions());
    }

    #[test]
    fn a_layout_is_the_same_for_a_seed_whatever_the_threads() {
        let n = 5000;
        let edges = random_edges(n, 15000, 5);
        let (src, tgt): (Vec<u32>, Vec<u32>) = edges.into_iter().unzip();
        let run = || {
            layout::<2>(
                n,
                &src,
                &tgt,
                &vec![0.0; n],
                None,
                &[],
                &[],
                Forces::default(),
                Some(9),
                {
                    Options {
                        ticks: 30,
                        ..Options::default()
                    }
                },
            )
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(run);
        let many = run();
        assert_eq!(one.pos, many.pos);
        assert_eq!(one.sizes, many.sizes);
        assert_eq!(one.sizes[0], n);
        assert!(*one.sizes.last().expect("a level") <= COARSEST);
        assert!(one.pos.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn three_dimensions_pins_groups_and_collision_run_through_the_levels() {
        let n = 2000;
        let edges = random_edges(n, 6000, 6);
        let (src, tgt): (Vec<u32>, Vec<u32>) = edges.into_iter().unzip();
        let cluster: Vec<u32> = (0..n as u32).map(|i| 1 + i % 2).collect();
        let forces = Forces {
            cluster: true,
            cluster_strength: 0.5,
            collision: 0.5,
            ..Forces::default()
        };
        let pins = [(0, [100.0, -50.0, 20.0]), (1999, [0.0, 0.0, 0.0])];
        let radius = vec![2.0; n];
        let options = Options {
            ticks: 40,
            ..Options::default()
        };
        let out = layout::<3>(
            n,
            &src,
            &tgt,
            &radius,
            Some((cluster.clone(), 2)),
            &pins,
            &[],
            forces,
            Some(1),
            options,
        );
        assert!(out.sizes.len() > 4);
        assert_eq!(out.pos[0], pins[0].1);
        assert_eq!(out.pos[1999], pins[1].1);
        assert!(out.pos.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn a_start_runs_the_finest_level_alone_and_a_settled_one_stays_put() {
        // A 40 by 40 grid
        let n = 1600;
        let (src, tgt): (Vec<u32>, Vec<u32>) = (0..n as u32)
            .flat_map(|i| {
                [
                    (i % 40 < 39).then_some((i, i + 1)),
                    (i < 1560).then_some((i, i + 40)),
                ]
            })
            .flatten()
            .unzip();
        let run = |start: &[(usize, [f64; 2])], seed| {
            let radius = vec![0.0; n];
            let forces = Forces::default();
            layout::<2>(
                n,
                &src,
                &tgt,
                &radius,
                None,
                &[],
                start,
                forces,
                Some(seed),
                Options::default(),
            )
        };
        let settled = run(&[], 1);
        assert!(settled.sizes.len() > 4);
        let start: Vec<(usize, [f64; 2])> = settled.pos.iter().copied().enumerate().collect();
        let again = run(&start, 2);
        assert_eq!(again.sizes, vec![n]);
        // A start for every node leaves nothing to the seed
        assert_eq!(again.pos, run(&start, 3).pos);
        let length = |pos: &[[f64; 2]]| {
            let d = |s: u32, t: u32| {
                let (a, b) = (pos[s as usize], pos[t as usize]);
                (a[0] - b[0]).hypot(a[1] - b[1])
            };
            src.iter().zip(&tgt).map(|(&s, &t)| d(s, t)).sum::<f64>() / src.len() as f64
        };
        let moved = (0..n)
            .map(|i| {
                let (a, b) = (settled.pos[i], again.pos[i]);
                (a[0] - b[0]).hypot(a[1] - b[1])
            })
            .sum::<f64>()
            / n as f64;
        // About 3, where an edge is about 11 long and another start ends about 200 away
        assert!(moved < 0.5 * length(&settled.pos), "{moved}");
        // Nodes without a start are placed at random among those with one
        let half: Vec<(usize, [f64; 2])> = start.iter().copied().step_by(2).collect();
        let partial = run(&half, 2);
        assert_eq!(partial.sizes, vec![n]);
        assert!(partial.pos.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn a_small_graph_gets_the_best_of_several_starts() {
        // Without the restarts, some seeds fold a cube's corners into a plane
        let edges: Vec<(u32, u32)> = (0..8u32)
            .flat_map(|i| (0..3).map(move |b| (i, i ^ (1 << b))))
            .filter(|(i, j)| i < j)
            .collect();
        let (src, tgt): (Vec<u32>, Vec<u32>) = edges.into_iter().unzip();
        for seed in 1..=20 {
            let out = layout::<3>(
                8,
                &src,
                &tgt,
                &[0.0; 8],
                None,
                &[],
                &[],
                Forces::default(),
                Some(seed),
                Options::default(),
            );
            assert_eq!(out.sizes, vec![8]);
            let mid: Vec<f64> = (0..3)
                .map(|d| out.pos.iter().map(|p| p[d]).sum::<f64>() / 8.0)
                .collect();
            let radii: Vec<f64> = out
                .pos
                .iter()
                .map(|p| (0..3).map(|d| (p[d] - mid[d]).powi(2)).sum::<f64>().sqrt())
                .collect();
            let (lo, hi) = radii.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &r| {
                (lo.min(r), hi.max(r))
            });
            assert!(hi < 1.05 * lo, "seed {seed}: {radii:?}");
        }
    }
}
