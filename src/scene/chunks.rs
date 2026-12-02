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
//!   scene, or a node's own where `color_by=` colors the members ("fill", "border" and, with
//!   labels, "label_color"), and the children in order of their labels' priority
//!   ("label_order": the blocks, then the nodes by their edges, the most first);
//! - each child block, its number ("block"), and each child node, its ID ("node_id" and
//!   "node_id_hi", the low and high 32 bits) and its place among the tree's nodes ("member");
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
//! scene's nodes ("top"), each block's name ("names"), and where each block's chunk is among
//! them ("chunks": its start and length in bytes, or null for a block not drawn). Each chunk is
//! padded to a multiple of 12 bytes, so that in base64 each one is a run of the text that decodes
//! alone, its columns 4-byte aligned.
//!
//! Where the legend's swatches or the viewer's filters reach the members (see
//! `SceneBuilder.scene()`), the index has under "members" where their table is among the
//! chunks, after them, in the same format: its header has their count ("members") and their
//! numeric attributes ("filters", as the payload's header has the nodes'), and its columns are
//! the finest block of each member ("home"), the swatch that each falls under ("key", 0 for
//! none, else the swatch's place plus 1) and each filter's values ("member_<k>", less the
//! least, NaN for none), by the members' places among the tree's nodes.
//!
//! The tooltips of each block's children come with the chunks, as a JSON table for each block
//! drawn (see `Tips::table()`): a child block's name, its value of the level that made it
//! (named by `heads`), its nodes, the edges inside it and its hub, and a child node's ID, its
//! label where it differs, and its attributes.

use std::cmp::Reverse;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::{json, Value};

use super::payload::{ecv1, f32s, u32s, Column};
use super::tips::{Cell, Tips};
use super::{Members, Scene};
use crate::algorithms::levels::{BlockTree, Piece, NONE};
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
/// its hub's label or ID), and each node by its label or ID in `graph`; `heads` has, for a block
/// that a given level made, that level's attribute. Sets the scene's index of them, which its
/// payload has under "levels", and returns them, one after another, with each block's tooltips
/// (None for a block not drawn).
#[pyfunction]
#[pyo3(signature = (graph, scene, tree, drawn, names, heads, seed=None, forces=None))]
#[allow(clippy::too_many_arguments)]
pub fn level_chunks<'py>(
    py: Python<'py>,
    graph: &Graph,
    mut scene: PyRefMut<'_, Scene>,
    tree: PyRef<'_, BlockTree>,
    drawn: Vec<Option<usize>>,
    names: Vec<Option<String>>,
    heads: Vec<Option<String>>,
    seed: Option<Seed>,
    forces: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<Option<String>>)> {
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
    if names.len() != m || heads.len() != m {
        let (what, len) = if names.len() != m {
            ("names: a name", names.len())
        } else {
            ("heads: an attribute's name", heads.len())
        };
        return Err(value_error(format!(
            "{what} or None for each of the {m} blocks, not {len}"
        )));
    }
    if let Some(members) = &scene.members {
        let count = tree.ids.len();
        let lens = [
            members.color.as_ref().map(|c| c.0.len()),
            members.keys.as_ref().map(Vec::len),
        ];
        let filters = members.filters.iter().map(|f| Some(f.values.len()));
        if let Some(len) = lens
            .into_iter()
            .chain(filters)
            .flatten()
            .find(|&l| l != count)
        {
            return Err(value_error(format!(
                "the scene has {len} members, and the tree {count} nodes"
            )));
        }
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

    let tips = tips(py, graph, &tree, &colors, &names, &labels, &heads, label)?;

    let tree_ref: &BlockTree = &tree;
    let member_colors = scene
        .members
        .as_ref()
        .and_then(|mb| mb.color.as_ref())
        .map(|(fill, border)| (fill.as_slice(), border.as_slice()));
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
            member_colors,
        };
        (0..m)
            .into_par_iter()
            .map(|b| colors[b].map(|c| at.chunk(b, c)))
            .collect()
    });

    let mut bytes = Vec::new();
    let mut add = |mut chunk: Vec<u8>| {
        chunk.resize(chunk.len().div_ceil(ALIGN) * ALIGN, 0);
        let start = bytes.len();
        bytes.extend_from_slice(&chunk);
        [start, chunk.len()]
    };
    let index: Vec<_> = chunks.into_iter().map(|c| c.map(&mut add)).collect();
    let members = scene
        .members
        .as_ref()
        .and_then(|mb| member_table(mb, &tree.home))
        .map(add);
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
        "names": names,
        "chunks": index,
        "members": members,
    }));
    Ok((PyBytes::new(py, &bytes), tips))
}

/// The members' table (see above), if the legend's swatches or the filters reach them, with the
/// finest block of each member (`home`, as `BlockTree::home` has them)
fn member_table(members: &Members, home: &[usize]) -> Option<Vec<u8>> {
    if members.keys.is_none() && members.filters.is_empty() {
        return None;
    }
    let count = home.len();
    let names: Vec<String> = (0..members.filters.len())
        .map(|k| format!("member_{k}"))
        .collect();
    let mut columns = vec![("home", u32s(home))];
    if let Some(keys) = &members.keys {
        columns.push(("key", Column::U32(keys.clone())));
    }
    for (f, name) in members.filters.iter().zip(&names) {
        let values = f.values.iter().map(|&v| (v - f.min) as f32).collect();
        columns.push((name.as_str(), Column::F32(values)));
    }
    let filters: Vec<Value> = members
        .filters
        .iter()
        .zip(&names)
        .map(|(f, name)| {
            json!({
                "name": f.name,
                "of": "members",
                "column": name,
                "min": f.min,
                "max": f.max,
                "integer": f.integer,
                "missing": f.values.iter().filter(|v| v.is_nan()).count(),
            })
        })
        .collect();
    let Value::Object(fields) = json!({
        "version": 1,
        "members": count,
        "filters": filters,
    }) else {
        unreachable!("the header is an object")
    };
    Some(ecv1(fields, columns))
}

/// The tooltips of the children of each block drawn (`colors`), as JSON tables (see above)
#[allow(clippy::too_many_arguments)]
fn tips(
    py: Python<'_>,
    graph: &Graph,
    tree: &BlockTree,
    colors: &[Option<Colors>],
    names: &[String],
    labels: &[String],
    heads: &[Option<String>],
    label: impl Fn(u64) -> PyResult<String>,
) -> PyResult<Vec<Option<String>>> {
    let keys = ["name", "nodes", "edges", "hub", "id", "label"].map(|k| PyString::new(py, k));
    let heads: Vec<Option<Bound<PyString>>> = heads
        .iter()
        .map(|h| h.as_deref().map(|h| PyString::new(py, h)))
        .collect();
    let mut out = vec![None; tree.parent.len()];
    for (b, table) in out.iter_mut().enumerate() {
        if colors[b].is_none() {
            continue;
        }
        let piece = &tree.pieces[b];
        let mut tips = Tips::new(py);
        let [name, nodes, edges, hub, id, label_key] = &keys;
        for &c in &piece.blocks {
            let mut row = vec![(tips.key(name)?, Cell::Text(names[c].clone()))];
            if let Some(head) = &heads[c] {
                row.push((tips.key(head)?, Cell::Text(names[c].clone())));
            }
            row.push((tips.key(nodes)?, Cell::Int(tree.sizes[c])));
            row.push((tips.key(edges)?, Cell::Int(tree.inside[c])));
            if tree.hubs[c] != NONE as u64 {
                row.push((tips.key(hub)?, Cell::Text(label(tree.hubs[c])?)));
            }
            tips.push(row, None)?;
        }
        for &v in &piece.nodes {
            let text = tree.ids[v].to_string();
            let label = (labels[v] != text).then(|| labels[v].clone());
            let mut row = vec![(tips.key(id)?, Cell::Text(text))];
            if let Some(label) = label {
                row.push((tips.key(label_key)?, Cell::Text(label)));
            }
            let attrs = graph
                .node_by_id(tree.ids[v])
                .and_then(|n| n.attributes.as_ref());
            tips.push(row, attrs.map(|a| a.bind(py)))?;
        }
        tips.round()?;
        *table = Some(tips.table(None)?);
    }
    Ok(out)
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
    // Each member's fill and border, where `color_by=` colors them
    member_colors: Option<(&'a [usize], &'a [usize])>,
}

impl Chunks<'_> {
    /// The children's fills (`which` 0) or borders (1): the child blocks' `color`, and the child
    /// nodes' too unless the members have colors of their own
    fn colors_of(&self, piece: &Piece, color: u32, which: usize) -> Column {
        let blocks = std::iter::repeat_n(color, piece.blocks.len());
        Column::U32(match self.member_colors {
            Some(colors) => {
                let own = if which == 0 { colors.0 } else { colors.1 };
                blocks
                    .chain(piece.nodes.iter().map(|&v| own[v] as u32))
                    .collect()
            }
            None => blocks
                .chain(std::iter::repeat_n(color, piece.nodes.len()))
                .collect(),
        })
    }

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
            ("fill", self.colors_of(piece, fill, 0)),
            ("border", self.colors_of(piece, border, 1)),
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
            ("member", u32s(&piece.nodes)),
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
