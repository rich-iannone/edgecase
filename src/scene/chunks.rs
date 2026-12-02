//! The chunks of a summary that opens as it is zoomed into (W15): for each block of a `BlockTree`
//! under a top block that the summary draws, its piece in the payload's format (`ECV1`, see
//! `payload.rs`) with a header of its own, so that the viewer decodes one as it decodes the scene.
//!
//! A chunk's header has the block, its parent (null at the top), its size, the edges inside it,
//! its counts of children ("children", the child blocks, "blocks", then the child nodes,
//! "nodes"), of edges among them ("edges") and of links outside ("outside"), and the children's
//! names ("names": a child block's, then each node's label, or its ID without one). Its columns
//! are, for
//!
//! - each child: its middle and radius, relative to the block's disc ("x", "y" and "r", see
//!   `layout::nested`), its nodes ("size", 1 for a node), its colors, its top block's in the
//!   scene ("fill", "border" and, with labels, "label_color"), and the children in order of
//!   their labels' priority ("label_order": the blocks, then the nodes by their edges, the most
//!   first);
//! - each child block, its number ("block"), and each child node, its ID ("node_id" and
//!   "node_id_hi", the low and high 32 bits);
//! - each edge among the children, its ends ("src" and "tgt", as children) and the graph's edges
//!   it counts ("links");
//! - each of the children's links outside the piece ("out_child", "out_block", "out_node",
//!   "out_from" and "out_into", as `Piece::outside` has them): a child block's to each block,
//!   the finest that holds the node at the other end, and a child node's to each node, with its
//!   finest block and its place among that block's children (`u32::MAX` for a child block's).
//!   A child block's links to a node whose finest block holds the piece are to the node.
//!   Links to blocks that the summary doesn't draw are left out.
//!
//! The scene's header has the index of the chunks under "levels": the number of blocks, the seed
//! of their layout, each block's parent, size and edges inside, the most links between two of
//! the top blocks drawn ("links", as the summary's edge widths are by), the block of each of the
//! scene's nodes ("top"), and where each block's chunk is among them ("chunks": its start and
//! length in bytes, or null for a block not drawn). Each chunk is padded to a multiple of 12 bytes, so that
//! in base64 each one is a run of the text that decodes alone, its columns 4-byte aligned.

use std::cmp::Reverse;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::{json, Value};

use super::payload::{ecv1, f32s, u32s, Column};
use super::Scene;
use crate::algorithms::levels::{BlockTree, NONE};
use crate::graph::Graph;
use crate::layout::forces::forces_from;
use crate::layout::nested::{place, Positions, PIECE_FORCES};
use crate::utils::Seed;

/// What each chunk is padded to: 3 bytes to a run of base64, and 4 to a column
const ALIGN: usize = 12;

/// The colors of a block's children: its top block's fill, border and label color
type Colors = (u32, u32, Option<u32>);

/// The chunks of `tree`'s blocks for the summary `scene` that draws its top blocks, as its nodes
/// `drawn` (for each of `tree.top()`, its node, or `None` for one it doesn't draw): the pieces
/// laid out in those nodes' discs (see `BlockTree.positions()`) under `forces` (over
/// `PIECE_FORCES`) from `seed` (or a random one), each block named by `names` (or, for `None`, by
/// its hub's label or ID), and each node by its label or ID in `graph`. Sets the scene's index of
/// them, which its payload has under "levels", and returns them, one after another.
#[pyfunction]
#[pyo3(signature = (graph, scene, tree, drawn, names, seed=None, forces=None))]
#[allow(clippy::too_many_arguments)]
pub fn level_chunks<'py>(
    py: Python<'py>,
    graph: &Graph,
    mut scene: PyRefMut<'_, Scene>,
    tree: PyRef<'_, BlockTree>,
    drawn: Vec<Option<usize>>,
    names: Vec<Option<String>>,
    seed: Option<Seed>,
    forces: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let value_error = PyValueError::new_err;
    if scene.space.is_some() {
        return Err(value_error(
            "a summary's levels open in 2D only".to_string(),
        ));
    }
    let (k, m) = (tree.top.len(), tree.parent.len());
    let count = scene.nodes.x.len();
    if drawn.len() != k {
        return Err(value_error(format!(
            "drawn: a node of the scene or None for each of the {k} top blocks, not {}",
            drawn.len()
        )));
    }
    if let Some(i) = drawn.iter().flatten().find(|&&i| i >= count) {
        return Err(value_error(format!(
            "drawn: no node {i} in the scene, which has {count}"
        )));
    }
    if names.len() != m {
        return Err(value_error(format!(
            "names: a name or None for each of the {m} blocks, not {}",
            names.len()
        )));
    }
    let forces = forces_from(PIECE_FORCES, forces)?;
    // Within a JSON number's precision, as the index has it
    let seed = seed.map_or_else(|| rand::random::<u64>() >> 11, u64::from);
    let label = |id: u64| -> PyResult<String> {
        Ok(graph.label_from_id(id)?.unwrap_or_else(|| id.to_string()))
    };
    let labels: Vec<String> = tree
        .ids
        .iter()
        .map(|&id| label(id))
        .collect::<PyResult<_>>()?;
    let names: Vec<String> = names
        .into_iter()
        .zip(&tree.hubs)
        .map(|(name, &hub)| name.map_or_else(|| label(hub), Ok))
        .collect::<PyResult<_>>()?;

    // Each top block's disc as the scene draws it, and the colors of each drawn block's children
    let nodes = &scene.nodes;
    let label_colors = scene.labels.as_ref().map(|l| &l.colors);
    let mut top = vec![([0.0; 2], 0.0); k];
    let mut colors: Vec<Option<Colors>> = vec![None; m];
    let mut top_of_node: Vec<Option<usize>> = vec![None; count];
    for (t, &d) in drawn.iter().enumerate() {
        let Some(i) = d else { continue };
        top_of_node[i] = Some(tree.top[t]);
        if nodes.r[i] > 0.0 {
            // As the payload has them, so the levels follow from what the page holds
            let f = |v: f64| v as f32 as f64;
            top[t] = ([f(nodes.x[i]), f(nodes.y[i])], f(nodes.r[i]));
            colors[tree.top[t]] = Some((
                nodes.fill[i] as u32,
                nodes.border[i] as u32,
                label_colors.map(|c| c[i] as u32),
            ));
        }
    }
    // In preorder, a block's parent is before it
    for b in 0..m {
        if tree.parent[b] != NONE {
            colors[b] = colors[tree.parent[b]];
        }
    }
    // Each node's place among its finest block's children
    let mut slot = vec![u32::MAX; tree.ids.len()];
    for piece in &tree.pieces {
        for (i, &v) in piece.nodes.iter().enumerate() {
            slot[v] = (piece.blocks.len() + i) as u32;
        }
    }
    // The most links between two drawn top blocks, which the summary's edge widths are by:
    // each link between two is listed once in each one's piece, out of a child
    let mut root = vec![0usize; m];
    for b in 0..m {
        root[b] = if tree.parent[b] == NONE {
            b
        } else {
            root[tree.parent[b]]
        };
    }
    let mut most = 0u64;
    for &t in &tree.top {
        if colors[t].is_none() {
            continue;
        }
        let mut links: FxHashMap<usize, u64> = FxHashMap::default();
        for o in &tree.pieces[t].outside {
            if colors[o.1].is_some() {
                *links.entry(root[o.1]).or_default() += o.3;
            }
        }
        most = most.max(links.into_values().max().unwrap_or(0));
    }

    let tree_ref: &BlockTree = &tree;
    let chunks: Vec<Option<Vec<u8>>> = py.allow_threads(|| {
        let out = place(tree_ref, &top, forces, seed);
        let shown: Vec<bool> = colors.iter().map(Option::is_some).collect();
        let at = Chunks {
            tree: tree_ref,
            out: &out,
            names: &names,
            labels: &labels,
            slot: &slot,
            shown: &shown,
        };
        (0..m)
            .into_par_iter()
            .map(|b| colors[b].map(|c| at.chunk(b, c)))
            .collect()
    });

    let mut bytes = Vec::new();
    let mut index = Vec::with_capacity(m);
    for chunk in chunks {
        index.push(chunk.map(|mut chunk| {
            chunk.resize(chunk.len().div_ceil(ALIGN) * ALIGN, 0);
            let start = bytes.len();
            bytes.extend_from_slice(&chunk);
            [start, chunk.len()]
        }));
    }
    let parent: Vec<Option<usize>> = tree
        .parent
        .iter()
        .map(|&p| (p != NONE).then_some(p))
        .collect();
    scene.levels = Some(json!({
        "blocks": m,
        "seed": seed,
        "parent": parent,
        "sizes": tree.sizes,
        "inside": tree.inside,
        "links": most,
        "top": top_of_node,
        "chunks": index,
    }));
    Ok(PyBytes::new(py, &bytes))
}

/// What each block's chunk is made from: the tree, its positions, the names of its blocks and
/// the labels of its nodes, each node's place among its finest block's children, and whether
/// each block is drawn
struct Chunks<'a> {
    tree: &'a BlockTree,
    out: &'a Positions,
    names: &'a [String],
    labels: &'a [String],
    slot: &'a [u32],
    shown: &'a [bool],
}

impl Chunks<'_> {
    /// Block `b`'s chunk, its children in `colors`
    fn chunk(&self, b: usize, (fill, border, label): Colors) -> Vec<u8> {
        let (tree, out) = (self.tree, self.out);
        let piece = &tree.pieces[b];
        let (nb, nn) = (piece.blocks.len(), piece.nodes.len());
        let k = nb + nn;
        let (lo, hi) = (out.offsets[b], out.offsets[b + 1]);
        let outside: Vec<_> = piece.outside.iter().filter(|o| self.shown[o.1]).collect();

        let size: Vec<usize> = piece
            .blocks
            .iter()
            .map(|&c| tree.sizes[c] as usize)
            .chain(std::iter::repeat_n(1, nn))
            .collect();
        // The blocks first, then the nodes with the most edges
        let mut ends = vec![0u64; k];
        for &(a, c, count) in &piece.edges {
            ends[a] += count;
            ends[c] += count;
        }
        for o in &outside {
            ends[o.0] += o.3 + o.4;
        }
        let mut order: Vec<usize> = (0..k).collect();
        order[nb..].sort_by_key(|&i| (Reverse(ends[i]), i));
        let ids: Vec<u64> = piece.nodes.iter().map(|&v| tree.ids[v]).collect();
        let u32_of = |f: &dyn Fn(&(usize, usize, usize, u64, u64)) -> u32| {
            Column::U32(outside.iter().map(|o| f(o)).collect())
        };

        let mut columns = vec![
            (
                "x",
                Column::F32(out.at[lo..hi].iter().map(|p| p[0] as f32).collect()),
            ),
            (
                "y",
                Column::F32(out.at[lo..hi].iter().map(|p| p[1] as f32).collect()),
            ),
            ("r", f32s(&out.radius[lo..hi])),
            ("size", u32s(&size)),
            ("fill", Column::U32(vec![fill; k])),
            ("border", Column::U32(vec![border; k])),
        ];
        if let Some(label) = label {
            columns.push(("label_color", Column::U32(vec![label; k])));
        }
        columns.extend([
            ("label_order", u32s(&order)),
            ("block", u32s(&piece.blocks)),
            (
                "node_id",
                Column::U32(ids.iter().map(|&v| v as u32).collect()),
            ),
            (
                "node_id_hi",
                Column::U32(ids.iter().map(|&v| (v >> 32) as u32).collect()),
            ),
            (
                "src",
                Column::U32(piece.edges.iter().map(|e| e.0 as u32).collect()),
            ),
            (
                "tgt",
                Column::U32(piece.edges.iter().map(|e| e.1 as u32).collect()),
            ),
            (
                "links",
                Column::U32(piece.edges.iter().map(|e| e.2 as u32).collect()),
            ),
            ("out_child", u32_of(&|o| o.0 as u32)),
            ("out_block", u32_of(&|o| o.1 as u32)),
            (
                "out_node",
                u32_of(&|o| {
                    if o.2 == NONE {
                        u32::MAX
                    } else {
                        self.slot[o.2]
                    }
                }),
            ),
            ("out_from", u32_of(&|o| o.3 as u32)),
            ("out_into", u32_of(&|o| o.4 as u32)),
        ]);

        let names: Vec<&str> = piece
            .blocks
            .iter()
            .map(|&c| self.names[c].as_str())
            .chain(piece.nodes.iter().map(|&v| self.labels[v].as_str()))
            .collect();
        let parent = tree.parent[b];
        let Value::Object(fields) = json!({
            "version": 1,
            "block": b,
            "parent": (parent != NONE).then_some(parent),
            "size": tree.sizes[b],
            "inside": tree.inside[b],
            "children": k,
            "blocks": nb,
            "nodes": nn,
            "edges": piece.edges.len(),
            "outside": outside.len(),
            "names": names,
        }) else {
            unreachable!("the header is an object")
        };
        ecv1(fields, columns)
    }
}
