//! The levels of a summary that opens as it is zoomed into (W15): a tree of blocks under those
//! of `block_summary()`, each block's piece (its children and the edges at its level) small
//! enough to lay out and draw at once.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::algorithms::community_detection::louvain_of_pairs;
use crate::algorithms::contraction::Blocks;
use crate::graph::Graph;
use crate::layout::forces::forces_from;
use crate::layout::nested::{place, PIECE_FORCES};
use crate::utils::Seed;

/// The most nodes that a block has as children before they are split into blocks of their own,
/// and the most children that a split gives a piece: as many as the force layout lays out in
/// about a second
pub const LEVEL_MAX: usize = 20_000;

/// No block: the parent of a block at the top, and the block of a node outside the tree
pub(crate) const NONE: usize = usize::MAX;

/// The seed of each Louvain split, as `block_summary()`'s
const SEED: u64 = 42;

/// A block's piece: its children, and the edges they are the ends of at its level
#[derive(Debug, Default, PartialEq)]
pub struct Piece {
    /// The child blocks, the largest first (of those of a size, the one with the lowest node ID)
    pub blocks: Vec<usize>,
    /// The child nodes, as places in `BlockTree::ids`, in order
    pub nodes: Vec<usize>,
    /// The edges among the children, as `(a, b, edges)`, the children numbered blocks first and
    /// then nodes; sorted, with `a <= b` unless the graph is directed. A self-loop at a node is
    /// `(a, a)`, and the edges inside a child block are in its own piece.
    pub edges: Vec<(usize, usize, u64)>,
    /// The children's edges to the nodes outside the piece, as `(child, block, node, from,
    /// into)`, sorted by child: for a child block, those to each block, the finest that the node
    /// at the other end is in, and `node` is `NONE`; for a child node, those to each node at the
    /// other end (its place), with its finest block. A child block's edges to a node whose finest block
    /// holds the piece are listed by the node, as a child node's are. `from` counts the edges
    /// from the child and `into` those into it, all of them in `from` where the graph is
    /// undirected.
    pub outside: Vec<(usize, usize, usize, u64, u64)>,
}

/// The tree of blocks that `block_tree()` builds. The blocks are numbered in preorder, the top
/// ones in the order of `block_summary()`'s, so that a block's subtree is the blocks from it up
/// to its end (`ends`).
#[pyclass(module = "edgecase._core")]
pub struct BlockTree {
    /// The node IDs in the tree, sorted: a node's place is its index here
    pub ids: Vec<u64>,
    /// The block of each of `block_summary()`'s
    pub top: Vec<usize>,
    /// Each block's parent, `NONE` at the top
    pub parent: Vec<usize>,
    /// The end of each block's subtree, past its last block
    pub ends: Vec<usize>,
    /// The nodes in each block, at any level below it
    pub sizes: Vec<u64>,
    /// The edges with both ends in each block
    pub inside: Vec<u64>,
    /// Each block's member with the most edge ends (of edges with both ends in the tree), the
    /// lowest node ID on a tie: its node ID, or from `build()`, its place (`NONE` for an empty
    /// block)
    pub hubs: Vec<u64>,
    /// The finest block of each node: the one it is a child of
    pub home: Vec<usize>,
    /// Each block's piece
    pub pieces: Vec<Piece>,
    /// For a block that a given level made, the level (0 for the first below the top) and the
    /// group
    pub groups: Vec<Option<(usize, usize)>>,
}

/// A block as it is built, numbered as it is made
struct Raw {
    parent: usize,
    nodes: Vec<usize>,
    blocks: Vec<usize>,
    group: Option<(usize, usize)>,
}

/// `labels` (a community of each of `n` nodes, numbered from 0) made into from 2 to `most`
/// parts, for a split of more than `most` nodes: as they are where they are that many; else, a
/// single one cut in the nodes' order into as many parts as it takes to make them no larger
/// than `most`; or, with more than `most`, the `most / 2` largest kept and the others gathered,
/// largest first, into the rest of the parts, each of about an equal share of their nodes.
/// Numbered in order of each part's first node.
fn parts(mut labels: Vec<usize>, most: usize) -> Vec<usize> {
    let n = labels.len();
    let k = labels.iter().max().map_or(0, |&c| c + 1);
    if k < 2 {
        let p = n.div_ceil(most).clamp(2, most).min(n);
        return (0..n).map(|i| i * p / n).collect();
    }
    if k > most {
        let mut size = vec![0usize; k];
        for &c in &labels {
            size[c] += 1;
        }
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by_key(|&c| (std::cmp::Reverse(size[c]), c));
        let keep = most / 2;
        let mut part = vec![0usize; k];
        for (i, &c) in order[..keep].iter().enumerate() {
            part[c] = i;
        }
        let rest = &order[keep..];
        let share = rest
            .iter()
            .map(|&c| size[c])
            .sum::<usize>()
            .div_ceil(most - keep);
        let (mut bin, mut filled) = (keep, 0);
        for (j, &c) in rest.iter().enumerate() {
            part[c] = bin;
            filled += size[c];
            if filled >= share && bin + 1 < most && j + 1 < rest.len() {
                bin += 1;
                filled = 0;
            }
        }
        for c in labels.iter_mut() {
            *c = part[*c];
        }
    }
    let mut number: FxHashMap<usize, usize> = FxHashMap::default();
    for c in labels.iter_mut() {
        let next = number.len();
        *c = *number.entry(*c).or_insert(next);
    }
    labels
}

/// The tree of blocks over the nodes `0..n` (places, in the order of their IDs), each in the
/// top block of `top_of` (`k` of them; `NONE` for a node left out), and the edges `pairs` among
/// them, as `(source, target, weight)`.
///
/// A block's nodes are grouped first by the given `levels`, one for each level below the top:
/// the group of each node, those of a block with a group in the same child block, and those with
/// none its children as they are. Then a block of more than `most` nodes as children has them
/// split by Louvain (at `resolution`) on the subgraph they induce, taken as undirected, into
/// blocks of their own (see `parts()`), and so on down until no block has more.
pub fn build(
    top_of: &[usize],
    k: usize,
    levels: &[Vec<Option<usize>>],
    pairs: &[(usize, usize, f64)],
    directed: bool,
    most: usize,
    resolution: f64,
) -> BlockTree {
    let n = top_of.len();
    let mut raws: Vec<Raw> = (0..k)
        .map(|_| Raw {
            parent: NONE,
            nodes: Vec::new(),
            blocks: Vec::new(),
            group: None,
        })
        .collect();
    for (v, &b) in top_of.iter().enumerate() {
        if b != NONE {
            raws[b].nodes.push(v);
        }
    }

    // Down a level at a time from the top: the given level's groups, then the Louvain splits
    let mut frontier: Vec<usize> = (0..k).collect();
    let mut task_of = vec![NONE; n];
    let mut local = vec![0usize; n];
    let mut depth = 0;
    while !frontier.is_empty() {
        let mut next = Vec::new();
        if let Some(level) = levels.get(depth) {
            for &r in &frontier {
                let mut group: FxHashMap<usize, usize> = FxHashMap::default();
                let mut kept = Vec::new();
                for v in std::mem::take(&mut raws[r].nodes) {
                    let Some(label) = level[v] else {
                        kept.push(v);
                        continue;
                    };
                    let child = *group.entry(label).or_insert_with(|| {
                        raws.push(Raw {
                            parent: r,
                            nodes: Vec::new(),
                            blocks: Vec::new(),
                            group: Some((depth, label)),
                        });
                        raws.len() - 1
                    });
                    raws[child].nodes.push(v);
                }
                raws[r].nodes = kept;
                let mut made: Vec<usize> = group.into_values().collect();
                made.sort_unstable();
                raws[r].blocks.extend(&made);
                next.extend(made);
            }
        }

        let tasks: Vec<usize> = frontier
            .iter()
            .copied()
            .filter(|&r| raws[r].nodes.len() > most)
            .collect();
        if !tasks.is_empty() {
            for (t, &r) in tasks.iter().enumerate() {
                for (i, &v) in raws[r].nodes.iter().enumerate() {
                    task_of[v] = t;
                    local[v] = i;
                }
            }
            let mut buckets: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); tasks.len()];
            for &(s, t, w) in pairs {
                let task = task_of[s];
                if task != NONE && task == task_of[t] {
                    buckets[task].push((local[s], local[t], w));
                }
            }
            let splits: Vec<Vec<usize>> = tasks
                .par_iter()
                .zip(buckets.par_iter())
                .map(|(&r, bucket)| {
                    let size = raws[r].nodes.len();
                    let labels = louvain_of_pairs(size, bucket.iter().copied(), resolution, SEED);
                    parts(labels, most)
                })
                .collect();
            for (&r, labels) in tasks.iter().zip(splits) {
                let nodes = std::mem::take(&mut raws[r].nodes);
                let first = raws.len();
                let count = labels.iter().max().map_or(0, |&c| c + 1);
                for _ in 0..count {
                    raws.push(Raw {
                        parent: r,
                        nodes: Vec::new(),
                        blocks: Vec::new(),
                        group: None,
                    });
                }
                for (&v, &c) in nodes.iter().zip(&labels) {
                    raws[first + c].nodes.push(v);
                    task_of[v] = NONE;
                }
                raws[r].blocks.extend(first..first + count);
                next.extend(first..first + count);
            }
        }
        frontier = next;
        depth += 1;
    }

    // Each block's size, its lowest node, and its count of blocks, from the leaves up (a block
    // is made after its parent)
    let m = raws.len();
    let mut size = vec![0usize; m];
    let mut low = vec![NONE; m];
    let mut count = vec![1usize; m];
    for r in (0..m).rev() {
        size[r] += raws[r].nodes.len();
        low[r] = low[r].min(raws[r].nodes.first().copied().unwrap_or(NONE));
        let p = raws[r].parent;
        if p != NONE {
            size[p] += size[r];
            low[p] = low[p].min(low[r]);
            count[p] += count[r];
        }
    }
    for r in 0..m {
        let mut blocks = std::mem::take(&mut raws[r].blocks);
        blocks.sort_by_key(|&c| (std::cmp::Reverse(size[c]), low[c]));
        raws[r].blocks = blocks;
    }

    // Preorder, each subtree after its block
    let mut id = vec![0usize; m];
    let mut order = Vec::with_capacity(m);
    let mut stack: Vec<usize> = (0..k).rev().collect();
    while let Some(r) = stack.pop() {
        id[r] = order.len();
        order.push(r);
        stack.extend(raws[r].blocks.iter().rev());
    }
    let parent: Vec<usize> = order
        .iter()
        .map(|&r| match raws[r].parent {
            NONE => NONE,
            p => id[p],
        })
        .collect();
    let ends: Vec<usize> = order.iter().map(|&r| id[r] + count[r]).collect();
    let sizes: Vec<u64> = order.iter().map(|&r| size[r] as u64).collect();
    let top: Vec<usize> = (0..k).map(|b| id[b]).collect();
    let mut pieces: Vec<Piece> = order
        .iter()
        .map(|&r| Piece {
            blocks: raws[r].blocks.iter().map(|&c| id[c]).collect(),
            nodes: std::mem::take(&mut raws[r].nodes),
            ..Piece::default()
        })
        .collect();
    let groups: Vec<Option<(usize, usize)>> = order.iter().map(|&r| raws[r].group).collect();
    drop(raws);

    // Where each node and block is: its finest block, and its place among its parent's children
    let mut home = vec![NONE; n];
    let mut slot = vec![0usize; n];
    let mut block_slot = vec![0usize; m];
    let mut level = vec![0usize; m]; // The depth, from 1 at the top
    for b in 0..m {
        let piece = &pieces[b];
        for (i, &c) in piece.blocks.iter().enumerate() {
            block_slot[c] = i;
        }
        for (i, &v) in piece.nodes.iter().enumerate() {
            home[v] = b;
            slot[v] = piece.blocks.len() + i;
        }
        level[b] = if parent[b] == NONE {
            1
        } else {
            level[parent[b]] + 1
        };
    }
    let level_of = |b: usize| if b == NONE { 0 } else { level[b] };

    // Each edge at the finest piece both ends are in, and on each side, as an edge out of the
    // pieces below that one
    let mut direct = vec![0u64; m];
    let mut ends_of = vec![0u64; n];
    let mut among: Vec<(u32, u32, u32)> = Vec::new();
    // (piece, child, whether the other end is a node, the node or block at the other end, the
    // edge from the child). A child block's other end is the finest block of the node there, or
    // the node itself where that block is above the piece, so that it is drawn where it is open.
    let mut out: Vec<(u32, u32, bool, u32, bool)> = Vec::new();
    let other = |piece: usize, node: bool, v: usize| {
        let h = home[v];
        if node || (h != NONE && h <= piece && piece < ends[h]) {
            (true, v as u32)
        } else {
            (false, h as u32)
        }
    };
    for &(s, t, _) in pairs {
        ends_of[s] += 1;
        ends_of[t] += 1;
        let (mut a, mut b) = (home[s], home[t]);
        let (mut ca, mut cb) = (slot[s], slot[t]);
        let (mut node_a, mut node_b) = (true, true);
        while a != b {
            if level_of(a) >= level_of(b) {
                let (is_node, o) = other(a, node_a, t);
                out.push((a as u32, ca as u32, is_node, o, true));
                (ca, node_a, a) = (block_slot[a], false, parent[a]);
            } else {
                let (is_node, o) = other(b, node_b, s);
                out.push((b as u32, cb as u32, is_node, o, !directed));
                (cb, node_b, b) = (block_slot[b], false, parent[b]);
            }
        }
        if a != NONE {
            direct[a] += 1;
            let (x, y) = if directed || ca <= cb {
                (ca, cb)
            } else {
                (cb, ca)
            };
            among.push((a as u32, x as u32, y as u32));
        }
    }
    let mut inside = direct;
    for b in (0..m).rev() {
        if parent[b] != NONE {
            inside[parent[b]] += inside[b];
        }
    }
    let mut hubs = vec![(NONE, 0u64); m];
    for v in 0..n {
        let mut b = home[v];
        while b != NONE {
            let hub = &mut hubs[b];
            if hub.0 == NONE || ends_of[v] > hub.1 {
                *hub = (v, ends_of[v]);
            }
            b = parent[b];
        }
    }

    among.sort_unstable();
    for run in among.chunk_by(|x, y| x == y) {
        let (p, a, b) = run[0];
        pieces[p as usize]
            .edges
            .push((a as usize, b as usize, run.len() as u64));
    }
    out.sort_unstable_by_key(|&(p, c, is_node, o, _)| (p, c, is_node, o));
    for run in out.chunk_by(|x, y| (x.0, x.1, x.2, x.3) == (y.0, y.1, y.2, y.3)) {
        let (p, c, is_node, o, _) = run[0];
        let piece = &mut pieces[p as usize];
        let from = run.iter().filter(|e| e.4).count() as u64;
        let (c, o) = (c as usize, o as usize);
        let (block, node) = if is_node { (home[o], o) } else { (o, NONE) };
        piece
            .outside
            .push((c, block, node, from, run.len() as u64 - from));
    }

    BlockTree {
        ids: Vec::new(),
        top,
        parent,
        ends,
        sizes,
        inside,
        hubs: hubs.into_iter().map(|h| h.0 as u64).collect(),
        home,
        pieces,
        groups,
    }
}

/// The levels of what `plot(reduce={"to": "communities", "open": True})` draws: under each of
/// `blocks` (those of `block_summary()`), the tree of blocks that `build()` makes, each block
/// with its piece. `levels` gives the groups of a known hierarchy below the top, one list for
/// each level, with the group of each node of `blocks` in its order, or `None`; past them (or
/// without them), a block of more than `level_max` nodes is split by Louvain at `resolution`.
/// The nodes and edges outside the blocks are left out.
///
/// Each edge is counted at one level, in the piece of the finest block that both its ends are
/// in (or between top blocks, in `block_summary()`'s links), and as an edge out of each piece
/// below that, on each side. So building it is O(m) for each level of the tree.
#[pyfunction]
#[pyo3(signature = (graph, blocks, levels=None, level_max=LEVEL_MAX, resolution=1.0))]
pub fn block_tree(
    py: Python<'_>,
    graph: &Graph,
    blocks: PyRef<'_, Blocks>,
    levels: Option<Vec<Vec<Option<usize>>>>,
    level_max: usize,
    resolution: f64,
) -> PyResult<BlockTree> {
    let value_error = pyo3::exceptions::PyValueError::new_err;
    if level_max < 2 {
        return Err(value_error(format!(
            "level_max must be 2 or more, not {level_max}"
        )));
    }
    if !(resolution.is_finite() && resolution > 0.0) {
        return Err(value_error(format!(
            "resolution must be a positive number, not {resolution}"
        )));
    }
    let levels = levels.unwrap_or_default();
    let n = blocks.ids.len();
    if let Some(level) = levels.iter().find(|level| level.len() != n) {
        return Err(value_error(format!(
            "levels: a group or None for each of the {n} nodes, not {}",
            level.len()
        )));
    }
    let k = blocks.blocks.iter().max().map_or(0, |&b| b + 1);
    let weighted = graph.is_weighted();
    let directed = graph.is_directed();
    let edges = graph.get_edges_internal();
    let (ids, blocks_of) = (&blocks.ids, &blocks.blocks);
    py.allow_threads(|| {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| ids[i]);
        if let Some(w) = order.windows(2).find(|w| ids[w[0]] == ids[w[1]]) {
            return Err(value_error(format!(
                "blocks: the node {} is in more than one",
                ids[w[0]]
            )));
        }
        let sorted: Vec<u64> = order.iter().map(|&i| ids[i]).collect();
        let place: FxHashMap<u64, usize> =
            sorted.iter().enumerate().map(|(v, &id)| (id, v)).collect();
        let top_of: Vec<usize> = order.iter().map(|&i| blocks_of[i]).collect();
        let levels: Vec<Vec<Option<usize>>> = levels
            .iter()
            .map(|level| order.iter().map(|&i| level[i]).collect())
            .collect();
        let pairs: Vec<(usize, usize, f64)> = edges
            .iter()
            .filter_map(|e| {
                let w = if weighted {
                    e.weight.unwrap_or(1.0)
                } else {
                    1.0
                };
                Some((*place.get(&e.source)?, *place.get(&e.target)?, w))
            })
            .collect();
        let mut tree = build(&top_of, k, &levels, &pairs, directed, level_max, resolution);
        // As `block_summary()` gives them, 0 for an empty block
        tree.hubs = tree
            .hubs
            .iter()
            .map(|&v| sorted.get(v as usize).copied().unwrap_or(0))
            .collect();
        tree.ids = sorted;
        Ok(tree)
    })
}

#[pymethods]
impl BlockTree {
    fn __len__(&self) -> usize {
        self.parent.len()
    }

    /// The block of each of `block_summary()`'s blocks
    fn top(&self) -> Vec<usize> {
        self.top.clone()
    }

    /// For each block: its parent (`None` at the top), the end of its subtree (past its last
    /// block), the nodes in it, the edges inside it, and its hub's node ID
    #[allow(clippy::type_complexity)]
    fn blocks(&self) -> (Vec<Option<usize>>, Vec<usize>, Vec<u64>, Vec<u64>, Vec<u64>) {
        let parent = self
            .parent
            .iter()
            .map(|&p| (p != NONE).then_some(p))
            .collect();
        (
            parent,
            self.ends.clone(),
            self.sizes.clone(),
            self.inside.clone(),
            self.hubs.clone(),
        )
    }

    /// For each block that a given level made (of `block_tree()`'s `levels`), that level's place
    /// in them and the group; `None` for the others
    fn groups(&self) -> Vec<Option<(usize, usize)>> {
        self.groups.clone()
    }

    /// The node IDs in the tree, sorted, and the finest block of each
    fn homes(&self) -> (Vec<u64>, Vec<usize>) {
        (self.ids.clone(), self.home.clone())
    }

    /// The piece of block `b` (see `Piece`): its child blocks, the node IDs of its child nodes,
    /// the edges among them, and their edges out of it as `(child, block, node ID or None, from,
    /// into)`
    #[allow(clippy::type_complexity)]
    fn piece(
        &self,
        b: usize,
    ) -> PyResult<(
        Vec<usize>,
        Vec<u64>,
        Vec<(usize, usize, u64)>,
        Vec<(usize, usize, Option<u64>, u64, u64)>,
    )> {
        let Some(piece) = self.pieces.get(b) else {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "no block {b}; the tree has {}",
                self.pieces.len()
            )));
        };
        let nodes = piece.nodes.iter().map(|&v| self.ids[v]).collect();
        let outside = piece
            .outside
            .iter()
            .map(|&(c, block, node, from, into)| {
                (c, block, (node != NONE).then(|| self.ids[node]), from, into)
            })
            .collect();
        Ok((piece.blocks.clone(), nodes, piece.edges.clone(), outside))
    }

    /// The places of each block's children in its disc (see `layout::nested`), with the top
    /// blocks' discs at the middles `x`, `y` and radii `r`, in the order of `top()` (as the
    /// summary's plot draws them). The children of block `b`, as `piece(b)` has them (its child
    /// blocks, then its child nodes), are from `offsets[b]` to `offsets[b + 1]` of the middles
    /// `xs`, `ys` and radii `rs`, relative to the block's disc: its middle at 0 and its radius
    /// 1. The pieces are laid out under `forces` (over `PIECE_FORCES`) from `seed`, or at random
    /// without one. A top block of radius 0 isn't drawn: its pieces aren't laid out (their
    /// children all at 0, of radius 0), and links to it pull nothing.
    ///
    /// With `z`, the top blocks are spheres at depths `z` and the pieces are laid out in 3D
    /// inside them, the middles' depths `zs` returned last: `(offsets, xs, ys, rs, zs)`.
    #[pyo3(signature = (x, y, r, seed=None, forces=None, z=None))]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn positions(
        &self,
        py: Python<'_>,
        x: Vec<f64>,
        y: Vec<f64>,
        r: Vec<f64>,
        seed: Option<Seed>,
        forces: Option<&Bound<'_, PyDict>>,
        z: Option<Vec<f64>>,
    ) -> PyResult<Py<PyTuple>> {
        let k = self.top.len();
        if x.len() != k || y.len() != k || r.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "x, y and r: one for each of the {k} top blocks, not {}, {} and {}",
                x.len(),
                y.len(),
                r.len()
            )));
        }
        if let Some(z) = &z {
            if z.len() != k {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "z: one for each of the {k} top blocks, not {}",
                    z.len()
                )));
            }
        }
        let zs = z.as_deref().unwrap_or(&[]);
        if x.iter()
            .chain(&y)
            .chain(&r)
            .chain(zs)
            .any(|v| !v.is_finite())
            || r.iter().any(|&v| v < 0.0)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "x, y, z and r must be finite, and r not negative",
            ));
        }
        let forces = forces_from(PIECE_FORCES, forces)?;
        let seed = seed.map_or_else(rand::random, u64::from);
        let dim = if z.is_some() { 3 } else { 2 };
        let top: Vec<([f64; 3], f64)> = (0..k)
            .map(|i| ([x[i], y[i], zs.get(i).copied().unwrap_or(0.0)], r[i]))
            .collect();
        let out = py.allow_threads(|| place(self, &top, dim, forces, seed));
        let col = |d: usize| out.at.iter().map(|p| p[d]).collect::<Vec<f64>>();
        let (offsets, xs, ys) = (out.offsets.clone(), col(0), col(1));
        let tuple = if dim == 3 {
            (offsets, xs, ys, out.radius, col(2)).into_pyobject(py)?
        } else {
            (offsets, xs, ys, out.radius).into_pyobject(py)?
        };
        Ok(tuple.unbind())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tree's own count, by hand, of what each piece should hold
    fn check(tree: &BlockTree, pairs: &[(usize, usize, f64)], directed: bool, most: usize) {
        let m = tree.parent.len();
        // The blocks each node is in, from its finest up
        let chain = |v: usize| {
            let mut out = Vec::new();
            let mut b = tree.home[v];
            while b != NONE {
                out.push(b);
                b = tree.parent[b];
            }
            out
        };
        let within = |b: usize, v: usize| {
            let h = tree.home[v];
            h != NONE && b <= h && h < tree.ends[b]
        };
        for b in 0..m {
            let piece = &tree.pieces[b];
            assert!(piece.nodes.len() <= most, "block {b}");
            let size: u64 =
                piece.nodes.len() as u64 + piece.blocks.iter().map(|&c| tree.sizes[c]).sum::<u64>();
            assert_eq!(tree.sizes[b], size);
            for &c in &piece.blocks {
                assert_eq!(tree.parent[c], b);
            }
            let inside = pairs
                .iter()
                .filter(|&&(s, t, _)| within(b, s) && within(b, t))
                .count() as u64;
            assert_eq!(tree.inside[b], inside, "block {b}");
            // Each child's edges out of the piece
            let nb = piece.blocks.len();
            for (c, _) in piece
                .blocks
                .iter()
                .enumerate()
                .chain(piece.nodes.iter().enumerate().map(|(i, v)| (nb + i, v)))
            {
                let holds = |v: usize| {
                    if c < nb {
                        within(piece.blocks[c], v)
                    } else {
                        v == piece.nodes[c - nb]
                    }
                };
                let mut want: FxHashMap<(usize, usize), (u64, u64)> = FxHashMap::default();
                for &(s, t, _) in pairs {
                    for (x, y, from) in [(s, t, true), (t, s, false)] {
                        if holds(x) && !within(b, y) {
                            let h = tree.home[y];
                            let key = if c < nb && !(h <= b && b < tree.ends[h]) {
                                (tree.home[y], NONE)
                            } else {
                                (tree.home[y], y)
                            };
                            let e = want.entry(key).or_default();
                            if from || !directed {
                                e.0 += 1;
                            } else {
                                e.1 += 1;
                            }
                        }
                    }
                }
                let got: FxHashMap<(usize, usize), (u64, u64)> = piece
                    .outside
                    .iter()
                    .filter(|e| e.0 == c)
                    .map(|e| ((e.1, e.2), (e.3, e.4)))
                    .collect();
                assert_eq!(got, want, "block {b}, child {c}");
            }
        }
        // Each edge at the finest level both its ends are in
        let mut counted = 0u64;
        for b in 0..m {
            counted += tree.pieces[b].edges.iter().map(|e| e.2).sum::<u64>();
        }
        let across = pairs
            .iter()
            .filter(|&&(s, t, _)| chain(s).last() != chain(t).last())
            .count() as u64;
        assert_eq!(counted + across, pairs.len() as u64);
        // Every node in a block, but those left out of the top
        let homed = tree.home.iter().filter(|&&h| h != NONE).count() as u64;
        assert_eq!(homed, tree.top.iter().map(|&t| tree.sizes[t]).sum::<u64>());
    }

    /// `groups` cliques of `size` nodes, joined in a ring by an edge from each to the next
    fn groups(groups: usize, size: usize) -> Vec<(usize, usize, f64)> {
        let mut pairs = Vec::new();
        for g in 0..groups {
            let at = g * size;
            for i in 0..size {
                for j in i + 1..size {
                    pairs.push((at + i, at + j, 1.0));
                }
            }
            pairs.push((at, ((g + 1) % groups) * size + 1, 1.0));
        }
        pairs
    }

    #[test]
    fn test_a_block_too_large_is_split() {
        let pairs = groups(6, 30);
        // Two top blocks of 90, three groups each, split at 40
        let top_of: Vec<usize> = (0..180).map(|v| v / 90).collect();
        let tree = build(&top_of, 2, &[], &pairs, false, 40, 1.0);
        check(&tree, &pairs, false, 40);
        assert_eq!(tree.top, vec![0, tree.ends[0]]);
        for &t in &tree.top {
            assert!(tree.pieces[t].nodes.is_empty());
            assert!(tree.pieces[t].blocks.len() >= 2);
        }
        // Each clique of 30 is a leaf of its own
        for b in 0..tree.parent.len() {
            if tree.parent[b] != NONE {
                assert_eq!(tree.sizes[b], 30);
                assert_eq!(tree.inside[b], 435);
            }
        }
    }

    #[test]
    fn test_directed_edges_keep_their_way() {
        let pairs = groups(4, 20);
        let top_of = vec![0; 80];
        let tree = build(&top_of, 1, &[], &pairs, true, 30, 1.0);
        check(&tree, &pairs, true, 30);
        let tree = build(&top_of, 1, &[], &pairs, false, 30, 1.0);
        check(&tree, &pairs, false, 30);
    }

    #[test]
    fn test_given_levels_then_louvain() {
        let pairs = groups(4, 20);
        let top_of = vec![0; 80];
        // Two given groups of 40, the last 10 nodes in none, under a split at 25
        let level: Vec<Option<usize>> = (0..80)
            .map(|v| if v >= 70 { None } else { Some(v / 40) })
            .collect();
        let tree = build(&top_of, 1, &[level], &pairs, false, 25, 1.0);
        check(&tree, &pairs, false, 25);
        let root = &tree.pieces[0];
        assert_eq!(root.blocks.len(), 2);
        assert_eq!(root.nodes, (70..80).collect::<Vec<_>>());
        // The larger first: 40, then 30, each split again
        let sizes: Vec<u64> = root.blocks.iter().map(|&c| tree.sizes[c]).collect();
        assert_eq!(sizes, vec![40, 30]);
        for &c in &root.blocks {
            assert!(tree.pieces[c].nodes.is_empty());
            // The split's blocks were made by no given level
            for &g in &tree.pieces[c].blocks {
                assert_eq!(tree.groups[g], None);
            }
        }
        let groups: Vec<_> = root.blocks.iter().map(|&c| tree.groups[c]).collect();
        assert_eq!(groups, vec![Some((0, 0)), Some((0, 1))]);
        assert_eq!(tree.groups[0], None);
    }

    #[test]
    fn test_nodes_left_out_and_self_loops() {
        let mut pairs = groups(2, 10);
        pairs.push((3, 3, 1.0));
        let mut top_of: Vec<usize> = (0..20).map(|v| v / 10).collect();
        top_of[19] = NONE;
        let pairs: Vec<_> = pairs
            .into_iter()
            .filter(|&(s, t, _)| s != 19 && t != 19)
            .collect();
        let tree = build(&top_of, 2, &[], &pairs, false, 100, 1.0);
        check(&tree, &pairs, false, 100);
        assert_eq!(tree.home[19], NONE);
        assert!(tree.pieces[0].edges.contains(&(3, 3, 1)));
    }

    #[test]
    fn test_parts() {
        // As they are where they are few enough, renumbered by their first node
        assert_eq!(parts(vec![1, 1, 0, 2], 3), vec![0, 0, 1, 2]);
        // One community, cut in order
        assert_eq!(parts(vec![0; 5], 2), vec![0, 0, 0, 1, 1]);
        assert_eq!(parts(vec![0; 7], 3), vec![0, 0, 0, 1, 1, 2, 2]);
        // Too many: the 2 largest kept, the rest gathered into 2 parts
        let labels = vec![0, 0, 0, 1, 1, 2, 3, 4, 5, 6];
        assert_eq!(parts(labels, 4), vec![0, 0, 0, 1, 1, 2, 2, 2, 3, 3]);
        // Every split gives at least 2 parts and at most `most`
        for n in [3, 10, 100] {
            for most in [2, 3, 7] {
                if n <= most {
                    continue;
                }
                for labels in [
                    vec![0; n],
                    (0..n).collect(),
                    (0..n).map(|i| i % 4).collect(),
                ] {
                    let p = parts(labels, most);
                    let k = p.iter().max().unwrap() + 1;
                    assert!((2..=most).contains(&k), "{n} {most} {k}");
                }
            }
        }
    }
}
