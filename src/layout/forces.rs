//! The force layout of the viewer's Layout tab (`simulation()` in `viewer.js`), in Rust: d3's
//! forces under Cosmograph's names. Each tick, with the heat `alpha`:
//!
//! - links pull or push each edge's ends toward `link_distance` apart, by `link_strength` over
//!   the lesser of their degrees, the one of more degree moving less (self-loops have no part)
//! - every node pushes every other away by `repulsion` over the distance, by Barnes-Hut
//! - `gravity` pulls each one toward the origin, by a tenth of it (`GRAVITY`) times the distance,
//!   and `cluster_strength` (with `cluster`) toward the center of its group
//! - with anchors (see `Simulation::anchor`, for the pieces of a `BlockTree`), each node is pulled
//!   toward the side of the layout where the blocks it links to outside it are
//! - `collision` (0 for none, and not scaled by the heat) pushes apart nodes that overlap, larger
//!   ones moving less
//! - then each keeps `friction` of its velocity, and moves by it, or is where it is pinned
//!
//! The heat moves toward its target (0, or `DRAG_HEAT` while a node is dragged) by `DECAY` a
//! tick, and below `ALPHA_MIN` with a target of 0, the layout has settled.
//!
//! The code is the same in any number of dimensions `D`, its tree a quadtree in two and an
//! octree in three. In either, a run here and one in the viewer from the same start give the
//! same positions to the bit: the arithmetic is the viewer's, step for step, in 64-bit floats. The
//! links and collisions move one node after another, each move seen by the next, so they run in
//! order (a multilevel layout runs the links across threads instead, see `Simulation::gather`);
//! repulsion, gravity and the moves are worked out for each node alone, across threads from
//! `PARALLEL_FROM` nodes. The one thing that ties a node's repulsion to the others' is the
//! seeded jiggle, drawn in order for nodes level on an axis; when a node needs it, the tick's
//! repulsion is worked out again in order from that node on. The tree is built across threads
//! too, the viewer's to the bit (see `Tree`).
//!
//! Positions here are in the simulation's units, about the origin. The viewer's scene units, and
//! the scale between them, are `ForceSimulation`'s.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Gravity's share of `gravity`
const GRAVITY: f64 = 0.1;
/// Barnes-Hut's θ², a cell being taken whole when its side is under θ times its distance
const THETA2: f64 = 0.81;
/// The least squared distance for repulsion
const DIST_MIN2: f64 = 1.0;
/// Past this depth, nodes share a leaf
const DEPTH: usize = 40;
/// How far the heat moves toward its target a tick: 1 - 0.001^(1/300), written as its bits, so
/// that no `pow` of a platform can make it differ from the viewer's (V8 gives these bits)
const DECAY: f64 = f64::from_bits(0x3f97_4f20_3e3e_5400);
/// Below this heat, with a target of 0, the layout has settled
pub const ALPHA_MIN: f64 = 0.001;
/// The heat that a node's drag holds the layout at
pub const DRAG_HEAT: f64 = 0.3;
/// From this many nodes, repulsion, gravity and the moves run across threads
const PARALLEL_FROM: usize = 512;
/// The primes of the collision grid's hash, one a dimension (Teschner et al.)
const PRIMES: [i32; 3] = [73_856_093, 19_349_663, 83_492_791];

/// The forces, by the names that the viewer and `plot()` share
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Forces {
    pub gravity: f64,
    pub repulsion: f64,
    pub link_strength: f64,
    pub link_distance: f64,
    pub friction: f64,
    pub collision: f64,
    /// Whether nodes are pulled toward their group's center
    pub cluster: bool,
    pub cluster_strength: f64,
}

impl Default for Forces {
    fn default() -> Self {
        Self {
            gravity: 0.25,
            repulsion: 1.0,
            link_strength: 1.0,
            link_distance: 10.0,
            friction: 0.85,
            collision: 0.0,
            cluster: false,
            cluster_strength: 0.1,
        }
    }
}

/// The viewer's jiggle: a draw from an LCG (Numerical Recipes' constants), from 1, made a
/// millionth wide about 0
struct Jiggle(u32);

impl Jiggle {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 as f64 / 4_294_967_296.0 - 0.5) * 1e-6
    }
}

/// A cell of the tree as repulsion walks it: its count, center of mass, and how far off (squared)
/// it is taken whole
#[derive(Clone, Copy)]
struct Packed<const D: usize> {
    count: f64,
    center: [f64; D],
    far: f64,
}

/// A node in the tree's making: its path down the tree, a digit of `D` bits a level from the
/// root, its place in the last tick's order, and itself
#[derive(Clone, Copy)]
struct Item {
    key: u128,
    rank: u32,
    node: u32,
}

/// A subtree, made on a thread of its own: its cells and nodes as in `Tree`, numbered from its
/// root, and its nodes' mass, the sum of their positions (by mass) and the least of their ranks
struct Subtree<const D: usize> {
    f: Vec<Packed<D>>,
    i: Vec<i32>,
    order: Vec<u32>,
    sorted: Vec<[f64; D]>,
    masses: Vec<f64>,
    sum: [f64; D],
    mass: f64,
    least: u32,
}

/// The top of the tree, above the subtrees made across threads: a subtree's index, or a cell
/// of the side given with its children by quadrant
enum Top {
    Subtree(usize),
    Split(f64, Vec<(usize, Top)>),
}

/// The tree, made again each tick, as the viewer's is. The viewer puts the nodes in one by one,
/// in the last tick's order; a cell splits when a node comes to it at another point from its
/// first, until `DEPTH`, and a leaf's nodes are a chain, its first node in and then the rest
/// from the last in. Each cell's sum is of its chain, or of its children's sums, the child
/// whose first node came last first. The tree's shape is the same in any order of putting in,
/// so here it is made from the nodes sorted by their paths down it, and by their ranks in the
/// last tick's order, which give the chains and the sums' order: across threads, to the bit.
///
/// The nodes of a multilevel layout's coarser levels have masses, the numbers of nodes they stand
/// for; a cell's count is then their sum, and its center their center of mass. A mass of 1 is
/// the viewer's, to the bit too
struct Tree<const D: usize> {
    /// The nodes in the tree's order, depth first, the children by quadrant, which makes the
    /// next tick's ranks, and the cells near one another near in memory too
    order: Vec<u32>,
    /// The nodes' positions in `order`, and their masses (none where all are 1)
    sorted: Vec<[f64; D]>,
    masses: Vec<f64>,
    /// The cells packed for the walk: each one's `Packed`, and in `pack_i`, `1 + K` a cell, -2
    /// and its children (0 for none, the root being cell 0), or for a leaf the run of its nodes
    /// in `order`
    pack_f: Vec<Packed<D>>,
    pack_i: Vec<i32>,
    items: Vec<Item>,
}

impl<const D: usize> Tree<D> {
    /// Children a cell
    const K: usize = 1 << D;

    fn new(n: usize) -> Self {
        assert!(
            D * DEPTH <= 128,
            "a path of {DEPTH} levels in {D} dimensions fits in 128 bits"
        );
        Self {
            order: (0..n as u32).collect(),
            sorted: vec![[0.0; D]; n],
            masses: Vec::new(),
            pack_f: Vec::new(),
            pack_i: Vec::new(),
            items: Vec::new(),
        }
    }

    /// The path down from the root at `corner` of side `side` to `at`: at each level the
    /// quadrant, its bit d set if `at` is at or past the cell's middle on axis d
    fn path(at: &[f64; D], mut corner: [f64; D], mut side: f64) -> u128 {
        let mut key = 0u128;
        for _ in 0..DEPTH {
            let mut q = 0;
            for d in 0..D {
                if at[d] >= corner[d] + side / 2.0 {
                    q |= 1 << d;
                }
            }
            key = key << D | q as u128;
            let h = side / 2.0;
            for d in 0..D {
                corner[d] += if q >> d & 1 == 1 { h } else { 0.0 };
            }
            side = h;
        }
        key
    }

    fn digit(key: u128, depth: usize) -> usize {
        (key >> (D * (DEPTH - 1 - depth))) as usize & (Self::K - 1)
    }

    /// Whether the cell of `items` at `depth` is a leaf: one node, at `DEPTH`, or all on one point
    fn leaf(items: &[Item], depth: usize, pos: &[[f64; D]]) -> bool {
        let (first, last) = (items[0], items[items.len() - 1]);
        items.len() == 1
            || depth >= DEPTH
            || (first.key == last.key
                && items
                    .iter()
                    .all(|it| pos[it.node as usize] == pos[first.node as usize]))
    }

    /// The children of the cell of `items` at `depth`, by quadrant, as runs of `items`
    fn children(items: &[Item], depth: usize) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let mut start = 0;
        (0..Self::K).filter_map(move |q| {
            let end = start + items[start..].partition_point(|it| Self::digit(it.key, depth) <= q);
            let run = (q, start, end);
            start = end;
            (run.1 < run.2).then_some(run)
        })
    }

    /// The sums and masses of `parts` (each with its least rank), the one of the greatest rank
    /// first
    fn sum_of(mut parts: Vec<(u32, [f64; D], f64)>) -> ([f64; D], f64) {
        parts.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let (mut sum, mut mass) = ([0.0; D], 0.0);
        for (_, s, m) in parts {
            for d in 0..D {
                sum[d] += s[d];
            }
            mass += m;
        }
        (sum, mass)
    }

    fn packed(count: f64, sum: [f64; D], side: f64) -> Packed<D> {
        let mut center = sum;
        for x in center.iter_mut() {
            *x /= count;
        }
        Packed {
            count,
            center,
            far: (side * side) / THETA2,
        }
    }

    /// The cell of `items` at `depth`, of side `side`, and its cells below, into `out`: its
    /// index there, the sum of its nodes' positions, their mass and the least of their ranks
    fn grow(
        items: &[Item],
        depth: usize,
        side: f64,
        pos: &[[f64; D]],
        mass: Option<&[f64]>,
        out: &mut Subtree<D>,
    ) -> (usize, [f64; D], f64, u32) {
        let stride = 1 + Self::K;
        let c = out.f.len();
        out.f.push(Self::packed(1.0, [0.0; D], side));
        out.i.extend(std::iter::repeat_n(0, stride));
        let (sum, count, least) = if Self::leaf(items, depth, pos) {
            // The chain: the first in, then the rest from the last in, its nodes sharing a key
            out.i[stride * c] = out.order.len() as i32;
            let (mut sum, mut count) = ([0.0; D], 0.0);
            let chain = std::iter::once(&items[0]).chain(items[1..].iter().rev());
            for it in chain {
                let at = pos[it.node as usize];
                let m = mass.map_or(1.0, |mass| mass[it.node as usize]);
                for d in 0..D {
                    sum[d] += at[d] * m;
                }
                count += m;
                out.order.push(it.node);
                out.sorted.push(at);
                if mass.is_some() {
                    out.masses.push(m);
                }
            }
            out.i[stride * c + 1] = out.order.len() as i32;
            (sum, count, items[0].rank)
        } else {
            out.i[stride * c] = -2;
            let mut parts = Vec::with_capacity(Self::K);
            for (q, start, end) in Self::children(items, depth) {
                let (kid, sum, count, least) =
                    Self::grow(&items[start..end], depth + 1, side / 2.0, pos, mass, out);
                out.i[stride * c + 1 + q] = kid as i32;
                parts.push((least, sum, count));
            }
            let least = parts.iter().map(|&(least, _, _)| least).min().unwrap();
            let (sum, count) = Self::sum_of(parts);
            (sum, count, least)
        };
        out.f[c] = Self::packed(count, sum, side);
        (c, sum, count, least)
    }

    /// The top of the tree down to runs of at most `grain` nodes, each a subtree in `runs`
    fn plan(
        items: &[Item],
        from: usize,
        depth: usize,
        side: f64,
        grain: usize,
        pos: &[[f64; D]],
        runs: &mut Vec<(usize, usize, usize, f64)>,
    ) -> Top {
        if items.len() <= grain || Self::leaf(items, depth, pos) {
            runs.push((from, from + items.len(), depth, side));
            return Top::Subtree(runs.len() - 1);
        }
        let kids = Self::children(items, depth)
            .map(|(q, start, end)| {
                let kid = &items[start..end];
                (
                    q,
                    Self::plan(kid, from + start, depth + 1, side / 2.0, grain, pos, runs),
                )
            })
            .collect();
        Top::Split(side, kids)
    }

    /// The top's cells into `pack_f` and `pack_i`, numbered from `next` depth first, over the
    /// subtrees that start at `offsets`: the index, sum, mass and least rank of `top`
    fn place(
        &mut self,
        top: &Top,
        next: &mut usize,
        subtrees: &[Subtree<D>],
        offsets: &[usize],
    ) -> (usize, [f64; D], f64, u32) {
        match top {
            Top::Subtree(s) => (
                offsets[*s],
                subtrees[*s].sum,
                subtrees[*s].mass,
                subtrees[*s].least,
            ),
            Top::Split(side, kids) => {
                let c = *next;
                *next += 1;
                let at = (1 + Self::K) * c;
                self.pack_i[at] = -2;
                let mut parts = Vec::with_capacity(Self::K);
                let mut least = u32::MAX;
                for (q, kid) in kids {
                    let (k, sum, m, l) = self.place(kid, next, subtrees, offsets);
                    self.pack_i[at + 1 + q] = k as i32;
                    parts.push((l, sum, m));
                    least = least.min(l);
                }
                let (sum, mass) = Self::sum_of(parts);
                self.pack_f[c] = Self::packed(mass, sum, *side);
                (c, sum, mass, least)
            }
        }
    }

    fn build(&mut self, pos: &[[f64; D]], mass: Option<&[f64]>, parallel: bool) {
        let n = pos.len();
        let (mut lo, mut hi) = ([f64::INFINITY; D], [f64::NEG_INFINITY; D]);
        for p in pos {
            for d in 0..D {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let mut extent = 1e-9_f64;
        for d in 0..D {
            extent = extent.max(hi[d] - lo[d]);
        }
        let side = extent * (1.0 + 1e-9) + 1e-9;

        // The nodes by their paths, and in the last tick's order where they share one
        let item = |(rank, &node): (usize, &u32)| Item {
            key: Self::path(&pos[node as usize], lo, side),
            rank: rank as u32,
            node,
        };
        let mut items = std::mem::take(&mut self.items);
        items.clear();
        let by = |it: &Item| (it.key, it.rank);
        if parallel {
            items.par_extend(self.order.par_iter().enumerate().map(item));
            items.par_sort_unstable_by_key(by);
        } else {
            items.extend(self.order.iter().enumerate().map(item));
            items.sort_unstable_by_key(by);
        }

        // The top, sized for each thread to have several subtrees, and the subtrees below it
        let grain = if parallel {
            (n / (8 * rayon::current_num_threads())).max(1024)
        } else {
            n
        };
        let mut runs = Vec::new();
        let top = Self::plan(&items, 0, 0, side, grain, pos, &mut runs);
        let make = |&(start, end, depth, side): &(usize, usize, usize, f64)| {
            let mut out = Subtree {
                f: Vec::new(),
                i: Vec::new(),
                order: Vec::with_capacity(end - start),
                sorted: Vec::with_capacity(end - start),
                masses: Vec::new(),
                sum: [0.0; D],
                mass: 0.0,
                least: 0,
            };
            let (_, sum, m, least) =
                Self::grow(&items[start..end], depth, side, pos, mass, &mut out);
            out.sum = sum;
            out.mass = m;
            out.least = least;
            out
        };
        let subtrees: Vec<Subtree<D>> = if parallel {
            runs.par_iter().map(make).collect()
        } else {
            runs.iter().map(make).collect()
        };

        // The top's cells first, then each subtree's, its children and nodes moved along by
        // where it starts
        let stride = 1 + Self::K;
        let mut tops = 0;
        let mut stack = vec![&top];
        while let Some(t) = stack.pop() {
            if let Top::Split(_, kids) = t {
                tops += 1;
                stack.extend(kids.iter().map(|(_, k)| k));
            }
        }
        let mut offsets = Vec::with_capacity(subtrees.len());
        let mut cells = tops;
        for s in &subtrees {
            offsets.push(cells);
            cells += s.f.len();
        }
        self.pack_f.clear();
        self.pack_f.resize(cells, Self::packed(1.0, [0.0; D], 0.0));
        self.pack_i.clear();
        self.pack_i.resize(cells * stride, 0);
        self.place(&top, &mut 0, &subtrees, &offsets);
        self.masses.clear();
        if mass.is_some() {
            self.masses.resize(n, 0.0);
        }

        let (_, mut rest_f) = self.pack_f.split_at_mut(tops);
        let (_, mut rest_i) = self.pack_i.split_at_mut(tops * stride);
        let (mut rest_o, mut rest_s) = (&mut self.order[..], &mut self.sorted[..]);
        let mut rest_m = &mut self.masses[..];
        let mut parts = Vec::with_capacity(subtrees.len());
        let mut first_node = 0;
        for (s, &offset) in subtrees.iter().zip(&offsets) {
            let (f, more_f) = rest_f.split_at_mut(s.f.len());
            let (i, more_i) = rest_i.split_at_mut(s.i.len());
            let (o, more_o) = rest_o.split_at_mut(s.order.len());
            let (p, more_s) = rest_s.split_at_mut(s.sorted.len());
            let (m, more_m) = rest_m.split_at_mut(s.masses.len());
            parts.push((s, f, i, o, p, m, [offset as i32, first_node as i32]));
            first_node += s.order.len();
            (rest_f, rest_i, rest_o, rest_s, rest_m) = (more_f, more_i, more_o, more_s, more_m);
        }
        let copy = |(s, f, i, o, p, m, [offset, first]): (
            &Subtree<D>,
            &mut [Packed<D>],
            &mut [i32],
            &mut [u32],
            &mut [[f64; D]],
            &mut [f64],
            [i32; 2],
        )| {
            f.copy_from_slice(&s.f);
            o.copy_from_slice(&s.order);
            p.copy_from_slice(&s.sorted);
            m.copy_from_slice(&s.masses);
            for (to, from) in i.chunks_exact_mut(stride).zip(s.i.chunks_exact(stride)) {
                if from[0] == -2 {
                    to[0] = -2;
                    for q in 1..stride {
                        to[q] = if from[q] == 0 { 0 } else { from[q] + offset };
                    }
                } else {
                    to[0] = from[0] + first;
                    to[1] = from[1] + first;
                }
            }
        };
        if parallel {
            parts.into_par_iter().for_each(copy);
        } else {
            parts.into_iter().for_each(copy);
        }
        self.items = items;
    }

    /// The push on the node at `o` in the tree's order, by `strength` (the repulsion's, negative,
    /// times the heat). Without `jiggle`, `None` if the node needs one
    fn push_on(
        &self,
        o: usize,
        strength: f64,
        mut jiggle: Option<&mut Jiggle>,
        stack: &mut Vec<usize>,
    ) -> Option<[f64; D]> {
        let stride = 1 + Self::K;
        let at = self.sorted[o];
        let mut a = [0.0; D];
        stack.clear();
        stack.push(0);
        while let Some(c) = stack.pop() {
            let cell = &self.pack_f[c];
            if cell.count == 0.0 {
                continue;
            }
            let mut x = [0.0; D];
            let mut l = 0.0;
            for d in 0..D {
                x[d] = cell.center[d] - at[d];
                l += x[d] * x[d];
            }
            // Far enough to be taken as one
            if cell.far < l {
                if l < DIST_MIN2 {
                    l = (DIST_MIN2 * l).sqrt();
                }
                let g = (strength * cell.count) / l;
                for d in 0..D {
                    a[d] += x[d] * g;
                }
                continue;
            }
            let i = stride * c;
            if self.pack_i[i] == -2 {
                for q in 1..=Self::K {
                    if self.pack_i[i + q] != 0 {
                        stack.push(self.pack_i[i + q] as usize);
                    }
                }
                continue;
            }
            for p in self.pack_i[i] as usize..self.pack_i[i + 1] as usize {
                if p == o {
                    continue;
                }
                let mut e = [0.0; D];
                let mut l = 0.0;
                for d in 0..D {
                    e[d] = self.sorted[p][d] - at[d];
                    if e[d] == 0.0 {
                        e[d] = jiggle.as_mut()?.next();
                    }
                    l += e[d] * e[d];
                }
                if l < DIST_MIN2 {
                    l = (DIST_MIN2 * l).sqrt();
                }
                let s = if self.masses.is_empty() {
                    strength
                } else {
                    strength * self.masses[p]
                };
                for d in 0..D {
                    a[d] += (e[d] * s) / l;
                }
            }
        }
        Some(a)
    }
}

/// The collision grid's cell for a coordinate, as JavaScript's `Math.imul` takes it
fn int32(v: f64) -> i32 {
    v as i64 as i32
}

/// An edge as one of its ends sees it, where links run across threads: the other end, the edge's
/// index twice over (plus 1 at its target), its strength times this end's share of the move
/// (negative at the target), and its span
#[derive(Clone, Copy)]
struct End {
    other: u32,
    edge: u32,
    pull: f64,
    span: f64,
}

/// The jiggle of edge `j` on axis `d` where its links run across threads: a millionth wide
/// about 0, as the viewer's, from SplitMix64 of the two
fn hashed_jiggle(j: usize, d: usize) -> f64 {
    let mut z = (j as u64 * 3 + d as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e-6
}

/// Anchors fixed in their directions from the layout's middle, at its rim, that pull each node
/// toward the side of the layout of what it links to outside it. For a node with `w_k` links to
/// the anchor in the direction `u_k`, of `w` links in all, the pull is toward
/// `middle + rim · Σ w_k u_k / Σ w_k`, by `strength` times its `share` of its links, `Σ w_k / w`;
/// `toward` is `Σ w_k u_k / w`
struct Anchors<const D: usize> {
    share: Vec<f64>,
    toward: Vec<[f64; D]>,
    strength: f64,
}

/// A force layout of `D` dimensions, a tick at a time.
///
/// A multilevel layout's coarser levels (see `multilevel`) give their nodes masses and their
/// edges weights and spans: a coarse node pushes as the nodes it stands for would, and is drawn
/// to the centers of groups by its mass; an edge's weight counts toward its ends' degrees and
/// its strength, and its span is its length as a multiple of `link_distance`. Without them, as
/// in the viewer, each is 1
pub struct Simulation<const D: usize> {
    forces: Forces,
    alpha: f64,
    target: f64,
    decay: f64,
    jiggle: Jiggle,
    /// The edges but self-loops, and each one's share of the move that its target takes and its
    /// strength, its weight over the lesser of its ends' degrees
    ls: Vec<u32>,
    lt: Vec<u32>,
    bias: Vec<f64>,
    weight: Vec<f64>,
    span: Option<Vec<f64>>,
    mass: Option<Vec<f64>>,
    /// With links run across threads (see `gather`): each node's edges, by node, and the nodes'
    /// moves
    gather: Option<(Vec<usize>, Vec<End>, Vec<[f64; D]>)>,
    pos: Vec<[f64; D]>,
    vel: Vec<[f64; D]>,
    pin: Vec<Option<[f64; D]>>,
    radius: Vec<f64>,
    /// Each node's group, 0 for none, and the number of groups
    cluster: Option<Vec<u32>>,
    groups: usize,
    anchors: Option<Anchors<D>>,
    tree: Tree<D>,
    /// The collision grid: each bucket's first node and each node's next, and its cell
    heads: Vec<i32>,
    chain: Vec<i32>,
    cells: Vec<[f64; D]>,
    parallel_from: usize,
}

impl<const D: usize> Simulation<D> {
    /// The layout of the nodes at `pos`, of radii `radius`, joined by `edges`, in the groups of
    /// `cluster` (each node's, 0 for none, with the number of groups), at the heat `alpha`
    pub fn new(
        pos: Vec<[f64; D]>,
        radius: Vec<f64>,
        edges: impl IntoIterator<Item = (usize, usize)>,
        cluster: Option<(Vec<u32>, usize)>,
        forces: Forces,
        alpha: f64,
    ) -> Self {
        let edges = edges.into_iter().map(|(s, t)| (s, t, 1.0, 1.0));
        Self::weighted(pos, radius, edges, None, cluster, forces, alpha)
    }

    /// As `new`, the edges with their weights and spans (`(source, target, weight, span)`), and
    /// the nodes with their masses
    pub fn weighted(
        pos: Vec<[f64; D]>,
        radius: Vec<f64>,
        edges: impl IntoIterator<Item = (usize, usize, f64, f64)>,
        mass: Option<Vec<f64>>,
        cluster: Option<(Vec<u32>, usize)>,
        forces: Forces,
        alpha: f64,
    ) -> Self {
        let n = pos.len();
        let (mut ls, mut lt, mut w, mut span) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (s, t, weight, length) in edges {
            if s != t {
                ls.push(s as u32);
                lt.push(t as u32);
                w.push(weight);
                span.push(length);
            }
        }
        let mut degree = vec![0.0_f64; n];
        for ((&s, &t), &w) in ls.iter().zip(&lt).zip(&w) {
            degree[s as usize] += w;
            degree[t as usize] += w;
        }
        let (bias, weight) = ls
            .iter()
            .zip(&lt)
            .zip(&w)
            .map(|((&s, &t), &w)| {
                let (a, b) = (degree[s as usize], degree[t as usize]);
                (a / (a + b), w / a.min(b))
            })
            .unzip();
        let span = span.iter().any(|&l| l != 1.0).then_some(span);
        let (cluster, groups) = match cluster {
            Some((c, g)) => (Some(c), g),
            None => (None, 0),
        };
        Self {
            forces,
            alpha,
            target: 0.0,
            decay: DECAY,
            jiggle: Jiggle(1),
            ls,
            lt,
            bias,
            weight,
            span,
            mass,
            gather: None,
            vel: vec![[0.0; D]; n],
            pin: vec![None; n],
            radius,
            cluster,
            groups,
            anchors: None,
            tree: Tree::new(n),
            heads: Vec::new(),
            chain: vec![0; n],
            cells: vec![[0.0; D]; n],
            parallel_from: PARALLEL_FROM,
            pos,
        }
    }

    pub fn positions(&self) -> &[[f64; D]] {
        &self.pos
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn forces(&self) -> Forces {
        self.forces
    }

    pub fn set_forces(&mut self, forces: Forces) {
        self.forces = forces;
    }

    /// Up to the heat `alpha`
    pub fn heat(&mut self, alpha: f64) {
        self.alpha = self.alpha.max(alpha);
    }

    /// The drag's heat as the target, or none
    pub fn hold(&mut self, on: bool) {
        self.target = if on { DRAG_HEAT } else { 0.0 };
    }

    /// Node `i` pinned at `at`, or let go
    pub fn pin(&mut self, i: usize, at: Option<[f64; D]>) {
        self.pin[i] = at;
    }

    /// The nodes put at `pos`, at rest
    pub fn place(&mut self, pos: Vec<[f64; D]>) {
        self.pos = pos;
        self.vel.fill([0.0; D]);
    }

    /// Each node pulled by `strength` toward anchors at the layout's rim, by its `share` of its
    /// links that are to them and the sum of their directions `toward` (see `Anchors`)
    pub fn anchor(&mut self, share: Vec<f64>, toward: Vec<[f64; D]>, strength: f64) {
        self.anchors = Some(Anchors {
            share,
            toward,
            strength,
        });
    }

    pub fn set_radii(&mut self, radius: Vec<f64>) {
        self.radius = radius;
    }

    /// The heat's step toward its target each tick, the viewer's `DECAY` unless set: a layout's
    /// finer levels cool faster
    pub fn set_decay(&mut self, decay: f64) {
        self.decay = decay;
    }

    /// The links force run across threads, or not. Across threads, each node takes the pull of
    /// each of its edges from where the nodes were before any of them moved, rather than the
    /// viewer's each after the last; the layout settles to the same balance of forces, by a
    /// different path. A link of no length on an axis is jiggled by a hash of the edge and the
    /// axis, not by the viewer's sequence
    pub fn gather(&mut self, on: bool) {
        if !on {
            self.gather = None;
            return;
        }
        let n = self.pos.len();
        let mut offsets = vec![0; n + 1];
        for (&s, &t) in self.ls.iter().zip(&self.lt) {
            offsets[s as usize + 1] += 1;
            offsets[t as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut at = offsets.clone();
        let none = End {
            other: 0,
            edge: 0,
            pull: 0.0,
            span: 0.0,
        };
        let mut ends = vec![none; offsets[n]];
        for (j, (&s, &t)) in self.ls.iter().zip(&self.lt).enumerate() {
            let span = self.span.as_ref().map_or(1.0, |span| span[j]);
            let (w, b) = (self.weight[j], self.bias[j]);
            for (node, other, side, share) in [(s, t, 0, 1.0 - b), (t, s, 1, -b)] {
                ends[at[node as usize]] = End {
                    other,
                    edge: 2 * j as u32 + side,
                    pull: w * share,
                    span,
                };
                at[node as usize] += 1;
            }
        }
        self.gather = Some((offsets, ends, vec![[0.0; D]; n]));
    }

    pub fn settled(&self) -> bool {
        self.alpha < ALPHA_MIN && self.target == 0.0
    }

    /// Up to `ticks` ticks, stopping once settled; whether it has
    pub fn step(&mut self, ticks: usize) -> bool {
        for _ in 0..ticks {
            if self.settled() {
                break;
            }
            self.tick();
        }
        self.settled()
    }

    fn parallel(&self) -> bool {
        self.pos.len() >= self.parallel_from
    }

    pub fn tick(&mut self) {
        self.alpha += (self.target - self.alpha) * self.decay;
        self.links();
        self.repel();
        self.pull();
        self.collide();
        let keep = self.forces.friction;
        let moved = |((p, v), pin): ((&mut [f64; D], &mut [f64; D]), &Option<[f64; D]>)| match pin {
            Some(at) => {
                *p = *at;
                *v = [0.0; D];
            }
            None => {
                for d in 0..D {
                    v[d] *= keep;
                    p[d] += v[d];
                }
            }
        };
        if self.parallel() {
            self.pos
                .par_iter_mut()
                .zip(self.vel.par_iter_mut())
                .zip(self.pin.par_iter())
                .for_each(moved);
        } else {
            self.pos
                .iter_mut()
                .zip(self.vel.iter_mut())
                .zip(self.pin.iter())
                .for_each(moved);
        }
    }

    fn links(&mut self) {
        let (strength, distance) = (self.forces.link_strength, self.forces.link_distance);
        if strength == 0.0 {
            return;
        }
        if self.gather.is_some() {
            return self.gathered_links(strength, distance);
        }
        for j in 0..self.ls.len() {
            let (s, t) = (self.ls[j] as usize, self.lt[j] as usize);
            let distance = match &self.span {
                Some(span) => distance * span[j],
                None => distance,
            };
            let mut x = [0.0; D];
            let mut l = 0.0;
            for d in 0..D {
                x[d] = self.pos[t][d] + self.vel[t][d] - self.pos[s][d] - self.vel[s][d];
                if x[d] == 0.0 {
                    x[d] = self.jiggle.next();
                }
                l += x[d] * x[d];
            }
            let mut l = l.sqrt();
            l = ((l - distance) / l) * self.alpha * strength * self.weight[j];
            let b = self.bias[j];
            for d in 0..D {
                x[d] *= l;
                self.vel[t][d] -= x[d] * b;
                self.vel[s][d] += x[d] * (1.0 - b);
            }
        }
    }

    /// The links force, each node's pulls worked out apart, across threads
    fn gathered_links(&mut self, strength: f64, distance: f64) {
        let Some((offsets, ends, moves)) = self.gather.as_mut() else {
            return;
        };
        let (pos, vel, alpha) = (&self.pos, &self.vel, self.alpha);
        let pull = |(i, out): (usize, &mut [f64; D])| {
            *out = [0.0; D];
            for end in &ends[offsets[i]..offsets[i + 1]] {
                let (s, t) = if end.edge & 1 == 0 {
                    (i, end.other as usize)
                } else {
                    (end.other as usize, i)
                };
                let mut x = [0.0; D];
                let mut l = 0.0;
                for d in 0..D {
                    x[d] = pos[t][d] + vel[t][d] - pos[s][d] - vel[s][d];
                    if x[d] == 0.0 {
                        x[d] = hashed_jiggle((end.edge >> 1) as usize, d);
                    }
                    l += x[d] * x[d];
                }
                let l = l.sqrt();
                let l = ((l - distance * end.span) / l) * alpha * strength * end.pull;
                for d in 0..D {
                    out[d] += x[d] * l;
                }
            }
        };
        if self.pos.len() >= self.parallel_from {
            moves.par_iter_mut().enumerate().for_each(pull);
        } else {
            moves.iter_mut().enumerate().for_each(pull);
        }
        for (v, m) in self.vel.iter_mut().zip(moves.iter()) {
            for d in 0..D {
                v[d] += m[d];
            }
        }
    }

    fn repel(&mut self) {
        let n = self.pos.len();
        if self.forces.repulsion == 0.0 || n < 2 {
            return;
        }
        let strength = -self.forces.repulsion * self.alpha;
        self.tree
            .build(&self.pos, self.mass.as_deref(), self.parallel());
        let tree = &self.tree;
        // Across threads, up to the first node that needs a jiggle, and from there in order
        let mut pushes: Vec<Option<[f64; D]>> = if self.parallel() {
            (0..n)
                .into_par_iter()
                .map_init(Vec::new, |stack, o| tree.push_on(o, strength, None, stack))
                .collect()
        } else {
            Vec::new()
        };
        let from = pushes
            .iter()
            .position(Option::is_none)
            .unwrap_or(pushes.len());
        pushes.truncate(from);
        let mut stack = Vec::new();
        for o in from..n {
            pushes.push(tree.push_on(o, strength, Some(&mut self.jiggle), &mut stack));
        }
        for (o, a) in pushes.into_iter().enumerate() {
            let v = &mut self.vel[tree.order[o] as usize];
            let a = a.expect("a push, with the jiggle");
            for d in 0..D {
                v[d] += a[d];
            }
        }
    }

    fn pull(&mut self) {
        let g = self.forces.gravity * GRAVITY * self.alpha;
        if g != 0.0 {
            let pull = |(v, p): (&mut [f64; D], &[f64; D])| {
                for d in 0..D {
                    v[d] -= p[d] * g;
                }
            };
            if self.parallel() {
                self.vel
                    .par_iter_mut()
                    .zip(self.pos.par_iter())
                    .for_each(pull);
            } else {
                self.vel.iter_mut().zip(self.pos.iter()).for_each(pull);
            }
        }
        self.gather_groups();
        self.pull_to_anchors();
    }

    /// The cluster force: each node toward the middle of its group
    fn gather_groups(&mut self) {
        let Some(cluster) = self
            .cluster
            .as_ref()
            .filter(|_| self.forces.cluster && self.groups > 0)
        else {
            return;
        };
        let c = self.forces.cluster_strength * self.alpha;
        if c == 0.0 {
            return;
        }
        let mut sum = vec![[0.0; D]; self.groups + 1];
        let mut count = vec![0.0; self.groups + 1];
        for (i, (p, &at)) in self.pos.iter().zip(cluster).enumerate() {
            let m = self.mass.as_ref().map_or(1.0, |mass| mass[i]);
            for d in 0..D {
                sum[at as usize][d] += p[d] * m;
            }
            count[at as usize] += m;
        }
        for ((v, p), &at) in self.vel.iter_mut().zip(&self.pos).zip(cluster) {
            if at == 0 {
                continue;
            }
            let at = at as usize;
            for d in 0..D {
                v[d] += (sum[at][d] / count[at] - p[d]) * c;
            }
        }
    }

    /// Each node toward its anchors, at the rim of the layout as it is: the anchors are at the
    /// distance from the nodes' middle of the edge of a disc (or a ball) as spread as they are
    fn pull_to_anchors(&mut self) {
        let Some(anchors) = &self.anchors else {
            return;
        };
        let c = anchors.strength * self.alpha;
        if c == 0.0 || self.pos.is_empty() {
            return;
        }
        let mass = |i: usize| self.mass.as_ref().map_or(1.0, |mass| mass[i]);
        let (mut middle, mut total) = ([0.0; D], 0.0);
        for (i, p) in self.pos.iter().enumerate() {
            let m = mass(i);
            for d in 0..D {
                middle[d] += p[d] * m;
            }
            total += m;
        }
        let middle = middle.map(|x| x / total);
        let mut spread = 0.0;
        for (i, p) in self.pos.iter().enumerate() {
            spread += mass(i) * (0..D).map(|d| (p[d] - middle[d]).powi(2)).sum::<f64>();
        }
        // A disc of radius r has a mean squared distance from its middle of r² / 2, a ball 3r² / 5
        let rim = (spread / total * (D + 2) as f64 / D as f64).sqrt();
        for ((v, p), (&share, toward)) in self
            .vel
            .iter_mut()
            .zip(&self.pos)
            .zip(anchors.share.iter().zip(&anchors.toward))
        {
            for d in 0..D {
                v[d] += ((middle[d] - p[d]) * share + toward[d] * rim) * c;
            }
        }
    }

    /// Collision, by a hashed grid of cells twice the largest radius across, of where each node
    /// is headed; each pair once, the later node to the earlier
    fn collide(&mut self) {
        let strength = self.forces.collision;
        if strength == 0.0 {
            return;
        }
        let n = self.pos.len();
        let rmax = self.radius.iter().fold(0.0_f64, |a, &r| a.max(r));
        if rmax <= 0.0 {
            return;
        }
        let size = 2.0 * rmax;
        let mut buckets = 1;
        while buckets < 2 * n {
            buckets *= 2;
        }
        let mask = (buckets - 1) as i32;
        let hash = |c: &[f64; D]| {
            let mut h = 0;
            for d in 0..D {
                h ^= int32(c[d]).wrapping_mul(PRIMES[d]);
            }
            (h & mask) as usize
        };
        self.heads.clear();
        self.heads.resize(buckets, -1);
        for i in 0..n {
            for d in 0..D {
                self.cells[i][d] = ((self.pos[i][d] + self.vel[i][d]) / size).floor();
            }
            let h = hash(&self.cells[i]);
            self.chain[i] = self.heads[h];
            self.heads[h] = i as i32;
        }
        let around = 3_usize.pow(D as u32);
        for i in 0..n {
            let mut at = [0.0; D];
            for d in 0..D {
                at[d] = self.pos[i][d] + self.vel[i][d];
            }
            let ri = self.radius[i];
            let ri2 = ri * ri;
            for k in 0..around {
                let mut cell = self.cells[i];
                let mut step = k;
                for x in cell.iter_mut() {
                    *x += (step % 3) as f64 - 1.0;
                    step /= 3;
                }
                let mut j = self.heads[hash(&cell)];
                while j >= 0 {
                    let jj = j as usize;
                    j = self.chain[jj];
                    if jj <= i || self.cells[jj] != cell {
                        continue;
                    }
                    let rj = self.radius[jj];
                    let r = ri + rj;
                    let mut x = [0.0; D];
                    let mut l = 0.0;
                    for d in 0..D {
                        x[d] = at[d] - self.pos[jj][d] - self.vel[jj][d];
                        l += x[d] * x[d];
                    }
                    if l >= r * r {
                        continue;
                    }
                    for d in 0..D {
                        if x[d] == 0.0 {
                            x[d] = self.jiggle.next();
                            l += x[d] * x[d];
                        }
                    }
                    let mut l = l.sqrt();
                    l = ((r - l) / l) * strength;
                    let rj2 = rj * rj;
                    let total = ri2 + rj2;
                    let share = rj2 / if total == 0.0 { 1.0 } else { total };
                    for d in 0..D {
                        x[d] *= l;
                        self.vel[i][d] += x[d] * share;
                        self.vel[jj][d] -= x[d] * (1.0 - share);
                    }
                }
            }
        }
    }
}

/// The forces of `forces` (a dict of the viewer's names) over `base`
pub(crate) fn forces_from(base: Forces, forces: Option<&Bound<'_, PyDict>>) -> PyResult<Forces> {
    let mut f = base;
    let Some(forces) = forces else {
        return Ok(f);
    };
    for (key, value) in forces.iter() {
        let key: String = key.extract()?;
        if key == "cluster" {
            f.cluster = value.extract()?;
            continue;
        }
        let v: f64 = value.extract()?;
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "the force '{key}' must be finite, not {v}"
            )));
        }
        match key.as_str() {
            "gravity" => f.gravity = v,
            "repulsion" => f.repulsion = v,
            "link_strength" => f.link_strength = v,
            "link_distance" => f.link_distance = v,
            "friction" => f.friction = v,
            "collision" => f.collision = v,
            "cluster_strength" => f.cluster_strength = v,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown force '{key}'; the forces are gravity, repulsion, link_strength, \
                     link_distance, friction, collision, cluster and cluster_strength"
                )))
            }
        }
    }
    Ok(f)
}

/// The viewer's simulation (`simulation(init)` in `viewer.js`), in its scene's units, with its
/// methods: a `Simulation` of two dimensions, or of three with `z`, whose units are 10 over the
/// nodes' mean spacing, about the frame's center (and 0 in depth). The spacing is the square root
/// of the area of their box in x and y (or else the frame's) over their count, or in three
/// dimensions that root over the cube root of their count (`cube_root()`). Its runs give the
/// viewer's positions to the bit
#[pyclass(module = "edgecase._core")]
pub struct ForceSimulation {
    sim: Either,
    scale: f64,
    origin: [f64; 3],
}

/// The simulation in two dimensions or three
enum Either {
    Flat(Simulation<2>),
    Deep(Simulation<3>),
}

/// `$body` with `$s` the simulation, of whichever dimensions
macro_rules! either {
    ($sim:expr, $s:ident => $body:expr) => {
        match $sim {
            Either::Flat($s) => $body,
            Either::Deep($s) => $body,
        }
    };
}

/// The cube root of `n`, as the viewer works it out: by Newton's method from the power of 2 at or
/// above it, in arithmetic that rounds alike everywhere, as a platform's `cbrt` needn't
fn cube_root(n: f64) -> f64 {
    let mut root = 1.0;
    while root * root * root < n {
        root *= 2.0;
    }
    for _ in 0..8 {
        root = (2.0 * root + n / (root * root)) / 3.0;
    }
    root
}

/// The points at `x`, `y` (and `z`) in the simulation's units
fn sim_positions<const D: usize>(
    origin: [f64; 3],
    scale: f64,
    cols: [&[f64]; D],
) -> PyResult<Vec<[f64; D]>> {
    let names = ["x", "y", "z"];
    for d in 1..D {
        if cols[d].len() != cols[0].len() {
            return Err(PyValueError::new_err(format!(
                "x has {} values and {} {}",
                cols[0].len(),
                names[d],
                cols[d].len()
            )));
        }
    }
    Ok((0..cols[0].len())
        .map(|i| std::array::from_fn(|d| (cols[d][i] - origin[d]) * scale))
        .collect())
}

/// The radii `r` (one, or one a node) in the simulation's units
fn sim_radii(scale: f64, r: &[f64], n: usize) -> PyResult<Vec<f64>> {
    match r.len() {
        1 => Ok(vec![r[0] * scale; n]),
        len if len == n => Ok(r.iter().map(|r| r * scale).collect()),
        len => Err(PyValueError::new_err(format!(
            "r has {len} radii for {n} nodes; give one, or one a node"
        ))),
    }
}

impl ForceSimulation {
    fn len(&self) -> usize {
        either!(&self.sim, s => s.positions().len())
    }

    fn three(&self) -> bool {
        matches!(self.sim, Either::Deep(_))
    }
}

#[pymethods]
impl ForceSimulation {
    /// The nodes at `x`, `y` (and `z`, in three dimensions), of radii `r` (one, or one a node),
    /// joined by the edges from `src` to `tgt`, in the frame `(x, y, width, height)`, in the
    /// groups of `cluster` (each node's, 0 for none, `groups` in all), with the viewer's `forces`
    /// and the heat `alpha`
    #[new]
    #[pyo3(signature = (x, y, r, src, tgt, frame, cluster=None, groups=0, forces=None, alpha=0.1, z=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        r: Vec<f64>,
        src: Vec<usize>,
        tgt: Vec<usize>,
        frame: (f64, f64, f64, f64),
        cluster: Option<Vec<u32>>,
        groups: usize,
        forces: Option<&Bound<'_, PyDict>>,
        alpha: f64,
        z: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let n = x.len();
        if src.len() != tgt.len() {
            return Err(PyValueError::new_err(format!(
                "src has {} ends and tgt {}",
                src.len(),
                tgt.len()
            )));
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
        let forces = forces_from(Forces::default(), forces)?;

        let (fx0, fy0, fw, fh) = frame;
        let origin = [fx0 + fw / 2.0, fy0 + fh / 2.0, 0.0];
        let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
        let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (&x, &y) in x.iter().zip(&y) {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let area = if (x1 - x0) * (y1 - y0) > 0.0 {
            (x1 - x0) * (y1 - y0)
        } else {
            fw * fh
        };
        let count = n.max(1) as f64;
        let spacing = match z {
            Some(_) => area.sqrt() / cube_root(count),
            None => (area / count).sqrt(),
        };
        let scale = 10.0
            / if spacing == 0.0 || spacing.is_nan() {
                1.0
            } else {
                spacing
            };

        let radius = sim_radii(scale, &r, n)?;
        let edges = src.into_iter().zip(tgt);
        let cluster = cluster.map(|c| (c, groups));
        let sim = match &z {
            Some(z) => Either::Deep(Simulation::new(
                sim_positions(origin, scale, [&x, &y, z])?,
                radius,
                edges,
                cluster,
                forces,
                alpha,
            )),
            None => Either::Flat(Simulation::new(
                sim_positions(origin, scale, [&x, &y])?,
                radius,
                edges,
                cluster,
                forces,
                alpha,
            )),
        };
        Ok(Self { sim, scale, origin })
    }

    /// The forces of `forces` changed, the rest kept
    fn set(&mut self, forces: &Bound<'_, PyDict>) -> PyResult<()> {
        either!(&mut self.sim, s => {
            let f = forces_from(s.forces(), Some(forces))?;
            s.set_forces(f);
        });
        Ok(())
    }

    /// Up to the heat `alpha`
    fn heat(&mut self, alpha: f64) {
        either!(&mut self.sim, s => s.heat(alpha));
    }

    /// The drag's heat as the target, or none
    fn hold(&mut self, on: bool) {
        either!(&mut self.sim, s => s.hold(on));
    }

    /// Node `i` pinned at `(x, y)` (or `(x, y, z)`), or let go with `x=None`
    #[pyo3(signature = (i, x=None, y=None, z=None))]
    fn pin(&mut self, i: usize, x: Option<f64>, y: Option<f64>, z: Option<f64>) -> PyResult<()> {
        let n = self.len();
        if i >= n {
            return Err(PyValueError::new_err(format!(
                "node {i} is not one of the {n}"
            )));
        }
        let (origin, scale) = (self.origin, self.scale);
        let at = |p: [f64; 3]| std::array::from_fn(|d| (p[d] - origin[d]) * scale);
        match (&mut self.sim, x, y, z) {
            (Either::Flat(s), None, _, _) => s.pin(i, None),
            (Either::Deep(s), None, _, _) => s.pin(i, None),
            (Either::Flat(s), Some(x), Some(y), None) => {
                let p: [f64; 3] = at([x, y, 0.0]);
                s.pin(i, Some([p[0], p[1]]));
            }
            (Either::Deep(s), Some(x), Some(y), Some(z)) => s.pin(i, Some(at([x, y, z]))),
            (Either::Flat(_), ..) => {
                return Err(PyValueError::new_err("a pin needs both x and y, and no z"))
            }
            (Either::Deep(_), ..) => return Err(PyValueError::new_err("a pin needs x, y and z")),
        }
        Ok(())
    }

    /// The nodes put at `x`, `y` (and `z`), at rest
    #[pyo3(signature = (x, y, z=None))]
    fn place(&mut self, x: Vec<f64>, y: Vec<f64>, z: Option<Vec<f64>>) -> PyResult<()> {
        let n = self.len();
        if x.len() != n {
            return Err(PyValueError::new_err(format!(
                "x has {} values for {n} nodes",
                x.len()
            )));
        }
        let (origin, scale) = (self.origin, self.scale);
        match (&mut self.sim, z) {
            (Either::Flat(s), None) => s.place(sim_positions(origin, scale, [&x, &y])?),
            (Either::Deep(s), Some(z)) => s.place(sim_positions(origin, scale, [&x, &y, &z])?),
            (Either::Flat(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "z is for a simulation in three dimensions",
                ))
            }
            (Either::Deep(_), None) => {
                return Err(PyValueError::new_err(
                    "a simulation in three dimensions needs z",
                ))
            }
        }
        Ok(())
    }

    /// The nodes' radii, one or one a node
    fn size(&mut self, r: Vec<f64>) -> PyResult<()> {
        let radius = sim_radii(self.scale, &r, self.len())?;
        either!(&mut self.sim, s => s.set_radii(radius));
        Ok(())
    }

    /// Up to `ticks` ticks, stopping once settled: the positions in the scene's units, the heat
    /// and whether it has settled, as `(x, y, alpha, settled)`, or in three dimensions
    /// `(x, y, z, alpha, settled)`
    #[pyo3(signature = (ticks=1))]
    fn step(&mut self, py: Python<'_>, ticks: usize) -> PyResult<PyObject> {
        let (origin, scale) = (self.origin, self.scale);
        let three = self.three();
        let (cols, alpha, settled) = either!(&mut self.sim, s => {
            let settled = py.allow_threads(|| s.step(ticks));
            let mut cols = vec![Vec::with_capacity(s.positions().len()); if three { 3 } else { 2 }];
            for p in s.positions() {
                for (d, col) in cols.iter_mut().enumerate() {
                    col.push(p[d] / scale + origin[d]);
                }
            }
            (cols, s.alpha(), settled)
        });
        let mut cols = cols.into_iter();
        let (x, y) = (cols.next().unwrap(), cols.next().unwrap());
        Ok(match cols.next() {
            Some(z) => (x, y, z, alpha, settled)
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            None => (x, y, alpha, settled)
                .into_pyobject(py)?
                .into_any()
                .unbind(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring of `n` with chords, about the origin, in units of the default link distance
    fn ring<const D: usize>(n: usize) -> (Vec<[f64; D]>, Vec<(usize, usize)>) {
        let pos = (0..n)
            .map(|i| {
                let a = i as f64 / 6.0;
                let mut p = [0.0; D];
                p[0] = 60.0 * a.cos();
                p[1] = 45.0 * a.sin();
                if D > 2 {
                    p[2] = 30.0 * (a / 2.0).sin();
                }
                p
            })
            .collect();
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push((i, (i + 1) % n));
            if i % 5 == 0 {
                edges.push((i, (i + 13) % n));
            }
        }
        (pos, edges)
    }

    fn run<const D: usize>(n: usize, parallel_from: usize, forces: Forces) -> Vec<[f64; D]> {
        let (pos, edges) = ring::<D>(n);
        let groups: Vec<u32> = (0..n as u32).map(|i| 1 + i % 2).collect();
        let mut sim = Simulation::new(pos, vec![2.0; n], edges, Some((groups, 2)), forces, 1.0);
        sim.parallel_from = parallel_from;
        assert!(sim.step(1000));
        sim.pos
    }

    #[test]
    fn decay_is_the_viewers() {
        assert!((DECAY - (1.0 - 0.001_f64.powf(1.0 / 300.0))).abs() < 1e-17);
    }

    #[test]
    fn a_run_from_scratch_settles_in_300_ticks() {
        let (pos, edges) = ring::<2>(40);
        let mut sim = Simulation::new(pos, vec![1.0; 40], edges, None, Forces::default(), 1.0);
        let mut ticks = 1;
        while !sim.step(1) {
            ticks += 1;
        }
        // From 1, the heat falls by DECAY a tick to below 0.001
        assert_eq!(ticks, 300);
        assert!(sim.pos.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn threads_change_no_bit_in_two_or_three_dimensions() {
        let all = Forces {
            collision: 1.0,
            cluster: true,
            ..Forces::default()
        };
        for forces in [Forces::default(), all] {
            assert_eq!(
                run::<2>(2000, usize::MAX, forces),
                run::<2>(2000, 0, forces)
            );
            assert_eq!(
                run::<3>(2000, usize::MAX, forces),
                run::<3>(2000, 0, forces)
            );
        }
    }

    #[test]
    fn nodes_level_on_an_axis_are_jiggled_in_order_across_threads() {
        // A grid, every node level with others on both axes, so that repulsion needs the jiggle
        let side = 40;
        let pos: Vec<[f64; 2]> = (0..side * side)
            .map(|i| [(i % side) as f64 * 3.0, (i / side) as f64 * 3.0])
            .collect();
        let edges: Vec<_> = (1..side * side).map(|i| (i - 1, i)).collect();
        let go = |parallel_from| {
            let mut sim = Simulation::new(
                pos.clone(),
                vec![1.0; pos.len()],
                edges.clone(),
                None,
                Forces::default(),
                1.0,
            );
            sim.parallel_from = parallel_from;
            sim.step(20);
            (sim.pos, sim.jiggle.0)
        };
        assert_eq!(go(usize::MAX), go(0));
    }

    #[test]
    fn gathered_links_change_no_bit_across_threads_and_hold_edges_about_as_long() {
        let n = 2000;
        let (pos, edges) = ring::<2>(n);
        let go = |gather: &[bool], parallel_from| {
            let mut sim = Simulation::new(
                pos.clone(),
                vec![1.0; n],
                edges.clone(),
                None,
                Forces::default(),
                1.0,
            );
            for &on in gather {
                sim.gather(on);
            }
            sim.parallel_from = parallel_from;
            assert!(sim.step(1000));
            sim.pos
        };
        let gathered = go(&[true], 0);
        assert_eq!(gathered, go(&[true], usize::MAX));
        // Off again, the links are the viewer's
        assert_eq!(go(&[true, false], 0), go(&[], 0));
        let length = |pos: &[[f64; 2]]| {
            let l: f64 = edges
                .iter()
                .map(|&(s, t)| {
                    ((pos[s][0] - pos[t][0]).powi(2) + (pos[s][1] - pos[t][1]).powi(2)).sqrt()
                })
                .sum();
            l / edges.len() as f64
        };
        let (a, b) = (length(&gathered), length(&go(&[], 0)));
        assert!((a / b - 1.0).abs() < 0.1, "{a} {b}");
    }

    #[test]
    fn coincident_nodes_and_deep_trees_stay_finite() {
        let mut pos = vec![[5.0, 5.0, 5.0]; 30];
        pos.extend((0..30).map(|i| [1e-12 * i as f64, 0.0, 0.0]));
        let mut sim = Simulation::new(
            pos,
            vec![1.0; 60],
            [(0, 1), (30, 31)],
            None,
            Forces::default(),
            1.0,
        );
        sim.step(50);
        assert!(sim.pos.iter().flatten().all(|v| v.is_finite()));
        // Pushed apart
        assert!(sim.pos[0] != sim.pos[1]);
    }

    #[test]
    fn the_cluster_force_draws_each_group_together_in_three_dimensions() {
        let spread = |pos: &[[f64; 3]]| {
            let xs: Vec<f64> = pos.iter().step_by(2).map(|p| p[0]).collect();
            xs.iter().cloned().fold(f64::MIN, f64::max)
                - xs.iter().cloned().fold(f64::MAX, f64::min)
        };
        let free = run::<3>(60, PARALLEL_FROM, Forces::default());
        let pulled = run::<3>(
            60,
            PARALLEL_FROM,
            Forces {
                cluster: true,
                cluster_strength: 0.5,
                ..Forces::default()
            },
        );
        assert!(spread(&pulled) < spread(&free));
    }

    #[test]
    fn a_pinned_node_stays_put_and_a_hold_keeps_it_running() {
        let (pos, edges) = ring::<2>(40);
        let mut sim = Simulation::new(pos, vec![1.0; 40], edges, None, Forces::default(), 0.1);
        sim.pin(0, Some([3.0, 4.0]));
        sim.hold(true);
        assert!(!sim.step(500));
        assert_eq!(sim.pos[0], [3.0, 4.0]);
        sim.hold(false);
        sim.pin(0, None);
        assert!(sim.step(1000));
    }
}
