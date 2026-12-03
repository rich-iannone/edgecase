//! The positions of a `BlockTree`'s pieces (W15): each piece laid out on its own and fitted into
//! its block's disc, so that a block opens into its children where it is drawn.
//!
//! - **Sizes.** A child's disc has an area in proportion to its nodes, as the summary's discs
//!   are (`plot(reduce=)`'s `proportional`), and the children cover `COVER` of their block's
//!   disc, inside its `BORDER`.
//! - **The layout.** Each piece is laid out alone, by the multilevel force layout under
//!   `PIECE_FORCES`, with its own seed (from the tree's and its block's number), the pieces at a
//!   level of the tree at once, each on a thread (or across them, if it is big).
//! - **Anchors.** A child that links outside the piece is pulled toward the side of the disc
//!   where what it links to is (see `Simulation::anchor`): for each link, the block outside that
//!   is placed as of the piece's level (the one that holds the node at the other end, among the
//!   children of the piece's ancestors or at the top), or, for a node of a piece above, that
//!   node. So a town's people who link to the next town sit on its side.
//! - **The fit.** The layout is scaled to put every child inside its block's disc less the
//!   border, about the middle of its bounds, and overlapping children are pushed apart (with a
//!   gap of `GAP` of their radii), in a few rounds.
//!
//! In 3D, a block is a sphere, and its piece is laid out in 3D and fitted inside it the same way
//! (the children's sizes still by area, as the 3D summary's are, so that a sphere seen from
//! afar is covered as a disc is).
//!
//! A piece's positions are relative to its block's disc, its middle at the origin and its radius
//! 1, so the levels agree wherever the block is drawn. They depend on the tree, the top level's
//! places and the seed alone, whatever the number of threads. A top block of radius 0 isn't
//! drawn: its pieces aren't laid out (their children are all at 0, of radius 0), and links to it
//! pull nothing.

use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::forces::Forces;
use super::multilevel::{anchored_layout, direction, Options};
use super::overlap::push_apart;
use crate::algorithms::levels::{BlockTree, NONE};

/// The share of a block's disc's radius at its edge that its children keep clear of, for its
/// outline
pub const BORDER: f64 = 0.06;

/// The share of a block's disc (inside its border) that its children's discs cover, as the
/// summary's cover its plot at most (`PROPORTIONAL_COVER`)
pub const COVER: f64 = 0.12;

/// The space that the fit keeps between children, as a share of their radii
const GAP: f64 = 0.1;

/// The rounds of the fit, each of pushing overlapping children apart and fitting them again
const ROUNDS: usize = 3;

/// The most passes of each round's pushing apart
const PASSES: usize = 50;

/// The strength of the pull toward the anchors, as the cluster force's
pub const ANCHOR: f64 = 0.1;

/// The forces that the pieces are laid out under: `plot()`'s (`PLOT_FORCES`), with the
/// viewer's gravity, which holds a piece round to fit its disc
pub const PIECE_FORCES: Forces = Forces {
    gravity: 0.25,
    repulsion: 1.0,
    link_strength: 1.0,
    link_distance: 10.0,
    friction: 0.85,
    collision: 0.0,
    cluster: false,
    cluster_strength: 0.1,
};

/// Each block's children's places in its disc: those of block `b`'s piece (its child blocks,
/// then its child nodes) are `offsets[b]..offsets[b + 1]`, each its middle (its `z` 0 in 2D)
/// and radius
pub struct Positions {
    pub offsets: Vec<usize>,
    pub at: Vec<[f64; 3]>,
    pub radius: Vec<f64>,
}

/// A block's disc (or sphere, in 3D): its middle and radius
pub type Disc = ([f64; 3], f64);

/// The seed of block `b`'s layout, from the tree's (SplitMix64's mix of the two)
fn block_seed(seed: u64, b: usize) -> u64 {
    let mut z = seed ^ (b as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The positions of every piece of `tree`, its top blocks' discs at the middles and radii of
/// `top` (in the order of `tree.top`, in any units), the pieces laid out in `dim` dimensions
/// (2 or 3) under `forces` from `seed`
pub fn place(tree: &BlockTree, top: &[Disc], dim: usize, forces: Forces, seed: u64) -> Positions {
    let mut placer = Placer::new(tree, top, dim, forces, seed);
    placer.lay_all(tree);
    placer.out
}

/// The pieces of a tree laid out as `place()` lays them, but one at a time, as they are wanted:
/// a piece's places are the same either way, since they depend on those of the levels above it
/// alone. Each method takes the tree that it was made for.
pub struct Placer {
    dim: usize,
    forces: Forces,
    seed: u64,
    out: Positions,
    // Each block's disc in the top level's units, once its parent's piece is laid out
    disc: Vec<Disc>,
    laid: Vec<bool>,
}

impl Placer {
    /// For the pieces of `tree`, its top blocks' discs at `top`, as `place()` takes them
    pub fn new(tree: &BlockTree, top: &[Disc], dim: usize, forces: Forces, seed: u64) -> Self {
        let m = tree.parent.len();
        let mut offsets = vec![0usize; m + 1];
        for b in 0..m {
            let piece = &tree.pieces[b];
            offsets[b + 1] = offsets[b] + piece.blocks.len() + piece.nodes.len();
        }
        let mut disc = vec![([0.0; 3], 0.0); m];
        for (&t, &d) in tree.top.iter().zip(top) {
            disc[t] = d;
        }
        Placer {
            dim,
            forces,
            seed,
            out: Positions {
                at: vec![[0.0; 3]; offsets[m]],
                radius: vec![0.0; offsets[m]],
                offsets,
            },
            disc,
            laid: vec![false; m],
        }
    }

    /// Block `b`'s piece laid out, its parent's laid out already
    fn piece(&self, tree: &BlockTree, b: usize) -> (Vec<[f64; 3]>, Vec<f64>) {
        let seed = block_seed(self.seed, b);
        if self.dim == 3 {
            lay_piece::<3>(tree, b, &self.disc, &self.out, self.forces, seed)
        } else {
            lay_piece::<2>(tree, b, &self.disc, &self.out, self.forces, seed)
        }
    }

    /// Block `b`'s piece as laid out, which places its child blocks' discs
    fn keep(&mut self, tree: &BlockTree, b: usize, (at, radius): (Vec<[f64; 3]>, Vec<f64>)) {
        let start = self.out.offsets[b];
        self.out.at[start..start + at.len()].copy_from_slice(&at);
        self.out.radius[start..start + radius.len()].copy_from_slice(&radius);
        let (middle, r) = self.disc[b];
        for (i, &c) in tree.pieces[b].blocks.iter().enumerate() {
            self.disc[c] = (at_in(middle, r, at[i]), r * radius[i]);
        }
        self.laid[b] = true;
    }

    /// Lay out block `b`'s piece, and those of the blocks that hold it first, unless they are
    pub fn lay(&mut self, tree: &BlockTree, b: usize) {
        if self.laid[b] {
            return;
        }
        let parent = tree.parent[b];
        if parent != NONE {
            self.lay(tree, parent);
        }
        let laid = self.piece(tree, b);
        self.keep(tree, b, laid);
    }

    /// Lay out every piece not laid out yet, those of a level of the tree at once, each on a
    /// thread (or across them, if it is big)
    pub fn lay_all(&mut self, tree: &BlockTree) {
        let all: Vec<usize> = (0..tree.parent.len()).collect();
        self.lay_these(tree, &all);
    }

    /// Lay out the pieces of `blocks`, and those of the blocks that hold them first, unless
    /// they are laid out already, as `lay_all()` lays them out
    pub fn lay_these(&mut self, tree: &BlockTree, blocks: &[usize]) {
        let m = tree.parent.len();
        let mut depth = vec![0usize; m];
        for b in 0..m {
            // In preorder, a block's parent is before it
            if tree.parent[b] != NONE {
                depth[b] = depth[tree.parent[b]] + 1;
            }
        }
        let mut todo = vec![false; m];
        for &b in blocks {
            let mut x = b;
            while x != NONE && !self.laid[x] && !todo[x] {
                todo[x] = true;
                x = tree.parent[x];
            }
        }
        let deepest = depth.iter().copied().max().unwrap_or(0);
        for level in 0..=deepest {
            let blocks: Vec<usize> = (0..m)
                .filter(|&b| depth[b] == level && todo[b] && !self.laid[b])
                .collect();
            if blocks.is_empty() {
                continue;
            }
            let work: Vec<usize> = blocks
                .iter()
                .map(|&b| {
                    let piece = &tree.pieces[b];
                    piece.blocks.len() + piece.nodes.len() + piece.edges.len()
                })
                .collect();
            let laid = across_threads(&work, |i| self.piece(tree, blocks[i]));
            for (&b, laid) in blocks.iter().zip(laid) {
                self.keep(tree, b, laid);
            }
        }
    }

    /// The places of block `b`'s children in its disc (as `Positions` has them), once its
    /// piece is laid out
    pub fn children(&self, b: usize) -> (&[[f64; 3]], &[f64]) {
        let (lo, hi) = (self.out.offsets[b], self.out.offsets[b + 1]);
        (&self.out.at[lo..hi], &self.out.radius[lo..hi])
    }

    /// Block `b`'s disc, its middle and radius in the top level's units, once its parent's
    /// piece is laid out
    pub fn disc(&self, b: usize) -> Disc {
        self.disc[b]
    }

    /// The places of the pieces laid out (those not laid out are at 0, of radius 0)
    pub fn positions(&self) -> &Positions {
        &self.out
    }
}

/// `lay(i)` for each of the pieces of a level, of `work[i]`: each piece bigger than a thread's
/// share of the level alone, across the threads, and the rest each on one thread, many at once (a
/// small piece's layout spends more on sharing its work among threads than it gains)
fn across_threads<T: Send>(work: &[usize], lay: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = rayon::current_num_threads();
    let total: usize = work.iter().sum();
    let mut out: Vec<Option<T>> = work.iter().map(|_| None).collect();
    let mut small = Vec::new();
    for (i, &w) in work.iter().enumerate() {
        if w * threads > total {
            out[i] = Some(lay(i));
        } else {
            small.push(i);
        }
    }
    // The biggest first, for the threads to finish together
    small.sort_by_key(|&i| std::cmp::Reverse(work[i]));
    let next = AtomicUsize::new(0);
    let laid: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(small.len()))
            .map(|_| {
                s.spawn(|| {
                    let one = rayon::ThreadPoolBuilder::new()
                        .num_threads(1)
                        .build()
                        .expect("a thread pool of one thread");
                    let mut mine = Vec::new();
                    loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = small.get(j) else {
                            return mine;
                        };
                        mine.push((i, one.install(|| lay(i))));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    for (i, t) in laid.into_iter().flatten() {
        out[i] = Some(t);
    }
    out.into_iter()
        .map(|t| t.expect("every piece laid out"))
        .collect()
}

/// The point at `at` in the disc of `middle` and radius `r`
fn at_in(middle: [f64; 3], r: f64, at: [f64; 3]) -> [f64; 3] {
    [
        middle[0] + r * at[0],
        middle[1] + r * at[1],
        middle[2] + r * at[2],
    ]
}

/// The length of `u` (by `hypot()` in 2D, as before 3D)
fn length<const D: usize>(u: &[f64; D]) -> f64 {
    if D == 2 {
        u[0].hypot(u[1])
    } else {
        u.iter().map(|x| x * x).sum::<f64>().sqrt()
    }
}

/// A direction at random, for the fit to push two children at the same point apart
fn way<const D: usize>(rng: &mut ChaCha8Rng) -> [f64; D] {
    if D == 2 {
        let angle = rng.gen_range(0.0..std::f64::consts::TAU);
        let mut u = [0.0; D];
        (u[0], u[1]) = (angle.cos(), angle.sin());
        u
    } else {
        direction::<D>(rng)
    }
}

/// The places of block `b`'s children in its disc, laid out in `D` dimensions, with `disc` and
/// `placed` holding those of the levels above it
fn lay_piece<const D: usize>(
    tree: &BlockTree,
    b: usize,
    disc: &[Disc],
    placed: &Positions,
    forces: Forces,
    seed: u64,
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let piece = &tree.pieces[b];
    let nb = piece.blocks.len();
    let k = nb + piece.nodes.len();
    if disc[b].1 == 0.0 {
        return (vec![[0.0; 3]; k], vec![0.0; k]);
    }
    let total = tree.sizes[b].max(1) as f64;
    let reach = 1.0 - BORDER;
    let radius: Vec<f64> = (0..k)
        .map(|i| {
            let size = if i < nb {
                tree.sizes[piece.blocks[i]] as f64
            } else {
                1.0
            };
            reach * (COVER * size / total).sqrt()
        })
        .collect();
    if k < 2 {
        return (vec![[0.0; 3]; k], radius);
    }

    let (mut src, mut tgt) = (Vec::new(), Vec::new());
    let mut links = vec![0.0; k];
    for &(a, c, count) in &piece.edges {
        if a != c {
            src.push(a as u32);
            tgt.push(c as u32);
            links[a] += count as f64;
            links[c] += count as f64;
        }
    }

    // Where what each child links to outside is, as of this level: a block that holds `b`
    // (whose node children are placed, but not where in it the rest are) is no direction
    let holds_b = |x: usize| x <= b && b < tree.ends[x];
    let where_is = |block: usize, node: usize| -> Option<[f64; 3]> {
        if holds_b(block) {
            if node == NONE {
                return None;
            }
            let home = &tree.pieces[block];
            let i = home.nodes.binary_search(&node).ok()?;
            let at = placed.at[placed.offsets[block] + home.blocks.len() + i];
            let (middle, r) = disc[block];
            return Some(at_in(middle, r, at));
        }
        let mut o = block;
        while tree.parent[o] != NONE && !holds_b(tree.parent[o]) {
            o = tree.parent[o];
        }
        (disc[o].1 > 0.0).then_some(disc[o].0)
    };
    let middle = disc[b].0;
    let mut placed_links = vec![0.0; k];
    let mut toward = vec![[0.0; D]; k];
    for &(c, block, node, from, into) in &piece.outside {
        let w = (from + into) as f64;
        links[c] += w;
        let Some(p) = where_is(block, node) else {
            continue;
        };
        let u: [f64; D] = std::array::from_fn(|d| p[d] - middle[d]);
        let l = length(&u);
        if l > 0.0 {
            placed_links[c] += w;
            for d in 0..D {
                toward[c][d] += w * u[d] / l;
            }
        }
    }
    let mut share = vec![0.0; k];
    for i in 0..k {
        if links[i] > 0.0 {
            share[i] = placed_links[i] / links[i];
            toward[i] = toward[i].map(|x| x / links[i]);
        }
    }
    let anchors = share
        .iter()
        .any(|&s| s > 0.0)
        .then_some((&share[..], &toward[..], ANCHOR));

    let layout = anchored_layout::<D>(
        k,
        &src,
        &tgt,
        &vec![0.0; k],
        None,
        &[],
        &[],
        anchors,
        forces,
        Some(seed),
        Options::default(),
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let at = fit(layout.pos, &radius, reach, &mut rng)
        .into_iter()
        .map(|p| std::array::from_fn(|d| if d < D { p[d] } else { 0.0 }))
        .collect();
    (at, radius)
}

/// The positions `pos` (in a layout's units) scaled about the middle of their bounds to put
/// circles (or balls) of `radius` at them inside the one of radius `reach` about the origin, those
/// that overlap pushed apart first in `ROUNDS` rounds (`rng` picking the way to push two at a
/// point)
fn fit<const D: usize>(
    mut pos: Vec<[f64; D]>,
    radius: &[f64],
    reach: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<[f64; D]> {
    let order: Vec<usize> = (0..pos.len()).collect();
    let mut pick = || Ok::<[f64; D], Infallible>(way::<D>(rng));
    let mut round = 0;
    loop {
        let middle: [f64; D] = std::array::from_fn(|d| {
            let (lo, hi) = pos
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(p[d]), hi.max(p[d]))
                });
            (lo + hi) / 2.0
        });
        let mut scale = f64::INFINITY;
        for (p, r) in pos.iter().zip(radius) {
            let d = length(&std::array::from_fn::<f64, D, _>(|e| p[e] - middle[e]));
            if d > 0.0 {
                scale = scale.min((reach - r) / d);
            }
        }
        if !scale.is_finite() {
            scale = 1.0;
        }
        if round == ROUNDS {
            return pos
                .iter()
                .map(|p| std::array::from_fn(|d| (p[d] - middle[d]) * scale))
                .collect();
        }
        let radii: Vec<f64> = radius.iter().map(|r| r / scale * (1.0 + GAP)).collect();
        let cell = 2.2 * radii.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
        let Ok(()) = push_apart(&mut pos, &radii, &order, 0.0, PASSES, cell, &mut pick);
        round += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::levels::build;

    /// `groups` cliques of `size` nodes in a row, each joined to the next by `bridges` edges,
    /// from its last nodes to the next one's first
    fn row(groups: usize, size: usize, bridges: usize) -> Vec<(usize, usize, f64)> {
        let mut pairs = Vec::new();
        for g in 0..groups {
            let at = g * size;
            for i in 0..size {
                for j in i + 1..size {
                    pairs.push((at + i, at + j, 1.0));
                }
            }
            if g + 1 < groups {
                for i in 0..bridges {
                    pairs.push((at + size - 1 - i, at + size + i, 1.0));
                }
            }
        }
        pairs
    }

    #[test]
    fn test_children_fit_their_disc_apart() {
        // Three top blocks of two cliques each, split at 25
        let pairs = row(6, 20, 3);
        let top_of: Vec<usize> = (0..120).map(|v| v / 40).collect();
        let tree = build(&top_of, 3, &[], &pairs, false, 25, 1.0);
        let top = [
            ([0.0; 3], 10.0),
            ([30.0, 0.0, 0.0], 10.0),
            ([60.0, 0.0, 0.0], 10.0),
        ];
        let out = place(&tree, &top, 2, PIECE_FORCES, 7);
        for b in 0..tree.parent.len() {
            let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
            for i in lo..hi {
                let [x, y, z] = out.at[i];
                assert_eq!(z, 0.0);
                assert!(x.hypot(y) + out.radius[i] <= 1.0 - BORDER + 1e-9, "{b} {i}");
                for j in lo..i {
                    let d = (x - out.at[j][0]).hypot(y - out.at[j][1]);
                    assert!(d >= (out.radius[i] + out.radius[j]) * 0.99, "{b} {i} {j}");
                }
            }
            // The children's areas are in proportion to their sizes, covering COVER
            let area: f64 = out.radius[lo..hi].iter().map(|r| r * r).sum();
            assert!((area - COVER * (1.0 - BORDER).powi(2)).abs() < 1e-9, "{b}");
        }
        // The same each time, and another seed gives another layout
        let again = place(&tree, &top, 2, PIECE_FORCES, 7);
        assert_eq!(out.at, again.at);
        assert_ne!(out.at, place(&tree, &top, 2, PIECE_FORCES, 8).at);
    }

    #[test]
    fn test_pieces_laid_out_one_at_a_time_are_as_placed() {
        let pairs = row(6, 20, 3);
        let top_of: Vec<usize> = (0..120).map(|v| v / 40).collect();
        let tree = build(&top_of, 3, &[], &pairs, false, 25, 1.0);
        let top = [
            ([0.0; 3], 10.0),
            ([30.0, 0.0, 0.0], 10.0),
            ([60.0, 0.0, 0.0], 10.0),
        ];
        let out = place(&tree, &top, 2, PIECE_FORCES, 7);
        // The deepest block first, which lays out the blocks that hold it
        let mut placer = Placer::new(&tree, &top, 2, PIECE_FORCES, 7);
        let deepest = tree.parent.len() - 1;
        assert_ne!(tree.parent[deepest], NONE);
        placer.lay(&tree, deepest);
        for b in (0..tree.parent.len()).rev() {
            placer.lay(&tree, b);
            let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
            let (at, radius) = placer.children(b);
            assert_eq!(at, &out.at[lo..hi], "{b}");
            assert_eq!(radius, &out.radius[lo..hi], "{b}");
        }
        // Those left, laid out all at once after some
        let mut placer = Placer::new(&tree, &top, 2, PIECE_FORCES, 7);
        placer.lay(&tree, deepest);
        placer.lay_all(&tree);
        assert_eq!(placer.positions().at, out.at);
        assert_eq!(placer.positions().radius, out.radius);
    }

    #[test]
    fn test_children_sit_on_the_side_of_what_they_link_to() {
        // Two top blocks side by side, each of two cliques, the cliques that link across
        // nearest each other
        let pairs = row(4, 20, 5);
        let top_of: Vec<usize> = (0..80).map(|v| v / 40).collect();
        let tree = build(&top_of, 2, &[], &pairs, false, 25, 1.0);
        let top = [([-20.0, 0.0, 0.0], 10.0), ([20.0, 0.0, 0.0], 10.0)];
        let out = place(&tree, &top, 2, PIECE_FORCES, 1);
        // The clique of each top block that links across, by its lowest node
        let x_of = |b: usize, node: usize| {
            let piece = &tree.pieces[b];
            let i = piece
                .blocks
                .iter()
                .position(|&c| tree.pieces[c].nodes.contains(&node))
                .unwrap();
            out.at[out.offsets[b] + i][0]
        };
        let (left, right) = (tree.top[0], tree.top[1]);
        assert!(x_of(left, 20) > x_of(left, 0));
        assert!(x_of(right, 40) < x_of(right, 60));
        // Inside the first clique, the nodes that link to the next are on its side
        let leaf = tree.home[0];
        let piece = &tree.pieces[leaf];
        let (mut bridged, mut rest) = (0.0, 0.0);
        for (i, &v) in piece.nodes.iter().enumerate() {
            let x = out.at[out.offsets[leaf] + piece.blocks.len() + i][0];
            if v >= 15 {
                bridged += x / 5.0;
            } else {
                rest += x / 15.0;
            }
        }
        assert!(bridged > rest, "{bridged} {rest}");
    }

    #[test]
    fn test_a_top_block_of_radius_0_is_not_drawn() {
        let pairs = row(4, 20, 5);
        let top_of: Vec<usize> = (0..80).map(|v| v / 40).collect();
        let tree = build(&top_of, 2, &[], &pairs, false, 25, 1.0);
        let (left, right) = (tree.top[0], tree.top[1]);
        // The right one undrawn, and with it at the left one's middle, where it is no direction
        let left_disc = ([-20.0, 0.0, 0.0], 10.0);
        let out = place(
            &tree,
            &[left_disc, ([20.0, 0.0, 0.0], 0.0)],
            2,
            PIECE_FORCES,
            1,
        );
        let at_middle = place(&tree, &[left_disc, left_disc], 2, PIECE_FORCES, 1);
        for b in right..tree.ends[right] {
            let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
            assert!(out.radius[lo..hi].iter().all(|&r| r == 0.0));
            assert!(out.at[lo..hi].iter().all(|&p| p == [0.0; 3]));
        }
        // The left one's own piece is pulled by neither
        let (lo, hi) = (out.offsets[left], out.offsets[left + 1]);
        assert_eq!(out.at[lo..hi], at_middle.at[lo..hi]);
        assert!(out.radius[lo..hi].iter().all(|&r| r > 0.0));
    }

    #[test]
    fn test_children_fit_their_sphere_apart_in_3d() {
        let pairs = row(6, 20, 3);
        let top_of: Vec<usize> = (0..120).map(|v| v / 40).collect();
        let tree = build(&top_of, 3, &[], &pairs, false, 25, 1.0);
        let top = [
            ([0.0; 3], 10.0),
            ([30.0, 0.0, 5.0], 10.0),
            ([60.0, 0.0, -5.0], 10.0),
        ];
        let out = place(&tree, &top, 3, PIECE_FORCES, 7);
        let dist = |p: [f64; 3], q: [f64; 3]| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        };
        let mut deep = 0.0_f64;
        for b in 0..tree.parent.len() {
            let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
            for i in lo..hi {
                let p = out.at[i];
                deep = deep.max(p[2].abs());
                assert!(
                    dist(p, [0.0; 3]) + out.radius[i] <= 1.0 - BORDER + 1e-9,
                    "{b} {i}"
                );
                for j in lo..i {
                    let d = dist(p, out.at[j]);
                    assert!(d >= (out.radius[i] + out.radius[j]) * 0.99, "{b} {i} {j}");
                }
            }
            // The sizes are by area, as in 2D
            let area: f64 = out.radius[lo..hi].iter().map(|r| r * r).sum();
            assert!((area - COVER * (1.0 - BORDER).powi(2)).abs() < 1e-9, "{b}");
        }
        // Laid out in depth, the same each time
        assert!(deep > 0.1, "{deep}");
        assert_eq!(out.at, place(&tree, &top, 3, PIECE_FORCES, 7).at);
        // One at a time, as placed
        let mut placer = Placer::new(&tree, &top, 3, PIECE_FORCES, 7);
        for b in (0..tree.parent.len()).rev() {
            placer.lay(&tree, b);
            let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
            assert_eq!(placer.children(b).0, &out.at[lo..hi], "{b}");
        }
    }

    #[test]
    fn test_children_sit_on_the_side_of_what_they_link_to_in_3d() {
        // Two top spheres one behind the other, the cliques that link across nearest
        let pairs = row(4, 20, 5);
        let top_of: Vec<usize> = (0..80).map(|v| v / 40).collect();
        let tree = build(&top_of, 2, &[], &pairs, false, 25, 1.0);
        let top = [([0.0, 0.0, -20.0], 10.0), ([0.0, 0.0, 20.0], 10.0)];
        let out = place(&tree, &top, 3, PIECE_FORCES, 1);
        let z_of = |b: usize, node: usize| {
            let piece = &tree.pieces[b];
            let i = piece
                .blocks
                .iter()
                .position(|&c| tree.pieces[c].nodes.contains(&node))
                .unwrap();
            out.at[out.offsets[b] + i][2]
        };
        let (front, back) = (tree.top[0], tree.top[1]);
        assert!(z_of(front, 20) > z_of(front, 0));
        assert!(z_of(back, 40) < z_of(back, 60));
    }
}
