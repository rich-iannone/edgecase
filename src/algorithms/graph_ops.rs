//! Graph algebra operations
//!
//! This module provides set-theoretic operations on graphs:
//! - union: combines two graphs (all nodes and edges from both)
//! - intersection: edges present in both graphs
//! - difference: edges in G1 but not in G2
//! - symmetric_difference: edges in either graph but not both
//! - compose: like union but also handles node label/attribute merging

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::edge_key::{KeySpec, Sameness};
use crate::graph::{Edge, Graph, Node};
use crate::temporal::{merged_edge_time, merged_node_time, EdgeTime, NodeTime};

/// Helper to create a normalized edge key for comparison.
/// For undirected graphs, ensures (min, max) ordering.
#[inline]
fn edge_key(source: u64, target: u64, directed: bool) -> (u64, u64) {
    if directed || source <= target {
        (source, target)
    } else {
        (target, source)
    }
}

/// Deep-copy an attribute dict so the result graph never shares a dict with an input.
fn copy_attrs(py: Python<'_>, attrs: &Option<Py<PyDict>>) -> PyResult<Option<Py<PyDict>>> {
    match attrs {
        Some(d) => Ok(Some(d.bind(py).copy()?.unbind())),
        None => Ok(None),
    }
}

/// `copy_attrs` for functions that don't hold a `Python` token.
fn copy_attrs_gil(attrs: &Option<Py<PyDict>>) -> PyResult<Option<Py<PyDict>>> {
    match attrs {
        Some(_) => Python::with_gil(|py| copy_attrs(py, attrs)),
        None => Ok(None),
    }
}

/// Merge two attribute dicts into a new one; keys in `high` win over keys in `low`.
fn merge_attrs(
    py: Python<'_>,
    low: &Option<Py<PyDict>>,
    high: &Option<Py<PyDict>>,
) -> PyResult<Option<Py<PyDict>>> {
    match (low, high) {
        (None, None) => Ok(None),
        (Some(_), None) => copy_attrs(py, low),
        (None, Some(_)) => copy_attrs(py, high),
        (Some(l), Some(h)) => {
            let merged = l.bind(py).copy()?;
            merged.update(h.bind(py).as_mapping())?;
            Ok(Some(merged.unbind()))
        }
    }
}

/// (id, source, target, weight, attributes, times, key) of an edge being merged by
/// `merge_graphs`; id is the first g1 edge's ID, or 0 for a pair only g2 has (numbered from g1's
/// next edge ID when added), times are the merged edges' times, the one whose values win first,
/// key is the edge key it brings, the winning edge's if it has one, and types is the type record
/// of the winning edge's attributes (see `kept_types()`)
type MergedEdge<'a> = (
    u64,
    u64,
    u64,
    Option<f64>,
    Option<Py<PyDict>>,
    Vec<Option<&'a EdgeTime>>,
    Option<Arc<KeySpec>>,
    u32,
);

fn node_attrs(g: &Graph, id: u64) -> Option<Py<PyDict>> {
    g.get_node(id).and_then(|n| n.attributes)
}

fn node_time(g: &Graph, id: u64) -> Option<&NodeTime> {
    g.get_nodes().get(&id).and_then(|n| n.time.as_deref())
}

fn node_types(g: &Graph, id: u64) -> u32 {
    g.get_nodes().get(&id).map_or(0, |n| n.types)
}

/// The type record of attributes merged from two elements: that of the one whose values win
/// (`high`), which gave the values of the attributes both have, or else the other's
fn kept_types(high: u32, low: u32) -> u32 {
    if high != 0 {
        high
    } else {
        low
    }
}

/// Build a result node from `primary` (falling back to `secondary` for nodes it
/// lacks): label from whichever graph has the node, attributes merged with
/// `primary`'s values winning. Used by intersection / (symmetric) difference.
fn merged_node(
    py: Python<'_>,
    id: u64,
    primary: &Graph,
    secondary: Option<&Graph>,
) -> PyResult<Node> {
    let in_p = primary.has_node_id(id);
    let sec = secondary.filter(|g| g.has_node_id(id));
    let label = if in_p {
        primary.label_from_id(id).ok().flatten()
    } else {
        None
    }
    .or_else(|| sec.and_then(|g| g.label_from_id(id).ok().flatten()));
    let high = if in_p { node_attrs(primary, id) } else { None };
    let low = sec.and_then(|g| node_attrs(g, id));
    let attributes = merge_attrs(py, &low, &high)?;
    let times = [node_time(primary, id), sec.and_then(|g| node_time(g, id))];
    let high_types = if in_p { node_types(primary, id) } else { 0 };
    Ok(Node {
        id,
        label,
        time: merged_node_time(py, id, &attributes, &times),
        attributes,
        types: kept_types(high_types, sec.map_or(0, |g| node_types(g, id))),
    })
}

/// Sorted node IDs, so results don't inherit hash-set ordering.
fn sorted_ids(ids: FxHashSet<u64>) -> Vec<u64> {
    let mut v: Vec<u64> = ids.into_iter().collect();
    v.sort_unstable();
    v
}

/// Shared body of `union` (calling graph wins) and `compose` (other graph wins).
///
/// Nodes merge by ID, and an edge of G2 merges with the same edge of G1. Wherever both graphs
/// carry a value for the same node or edge (label, attributes, edge weight), the
/// preferred graph's value wins and the other graph fills in what it lacks.
fn merge_graphs(py: Python<'_>, g1: &Graph, g2: &Graph, prefer_g2: bool) -> PyResult<Graph> {
    let directed = g1.is_directed();
    let weighted = g1.is_weighted() || g2.is_weighted();
    let mut result = Graph::new_rust(directed, weighted);
    let (lo, hi) = if prefer_g2 { (g1, g2) } else { (g2, g1) };

    // Nodes: G1's in G1 order, then G2-only nodes.
    let mut ids: Vec<u64> = g1.get_node_ids();
    let g1_ids: FxHashSet<u64> = ids.iter().copied().collect();
    ids.extend(
        g2.get_node_ids()
            .into_iter()
            .filter(|id| !g1_ids.contains(id)),
    );
    for node_id in ids {
        let label = if hi.has_node_id(node_id) {
            hi.label_from_id(node_id).ok().flatten()
        } else {
            lo.label_from_id(node_id).ok().flatten()
        };
        let low = if lo.has_node_id(node_id) {
            node_attrs(lo, node_id)
        } else {
            None
        };
        let high = if hi.has_node_id(node_id) {
            node_attrs(hi, node_id)
        } else {
            None
        };
        let attributes = merge_attrs(py, &low, &high)?;
        let times = [node_time(hi, node_id), node_time(lo, node_id)];
        result.add_node_rust(Node {
            id: node_id,
            label,
            time: merged_node_time(py, node_id, &attributes, &times),
            attributes,
            types: kept_types(node_types(hi, node_id), node_types(lo, node_id)),
        })?;
    }

    // Edges: all of G1's, then those only G2 has. An edge of G2 merges with the edge of G1 that
    // is the same edge: the same (normalized) endpoint pair, and the same edge key, or else
    // the same time. Edges that are the same pair up one for one (G2's second with G1's
    // second), so each graph's own parallel edges all stay. A merged edge takes values from
    // G2 only where G1's lacks them, unless G2 is the preferred graph, whose values win.
    let mut entries: Vec<MergedEdge> = Vec::new();
    // For each pair and sameness, G1's entries, and how many of them G2's edges have merged
    let mut g1_entries: FxHashMap<((u64, u64), Sameness), (Vec<usize>, usize)> =
        FxHashMap::default();
    for (from_g1, g, is_hi) in [(true, g1, !prefer_g2), (false, g2, prefer_g2)] {
        for edge in g.get_edges_internal() {
            if !result.has_node_id(edge.source) || !result.has_node_id(edge.target) {
                continue;
            }
            let key = (
                edge_key(edge.source, edge.target, directed),
                g.sameness(py, edge, false)?,
            );
            let same = g1_entries.entry(key).or_default();
            let found = if from_g1 {
                same.0.push(entries.len());
                None
            } else {
                same.0.get(same.1).copied().inspect(|_| same.1 += 1)
            };
            match found {
                None => {
                    // g1 is scanned first, so its edges keep their IDs and g2-only edges get
                    // fresh IDs above every g1 ID
                    let id = if from_g1 { edge.id } else { 0 };
                    entries.push((
                        id,
                        edge.source,
                        edge.target,
                        edge.weight,
                        copy_attrs(py, &edge.attributes)?,
                        vec![edge.time.as_deref()],
                        edge.key.clone(),
                        edge.types,
                    ));
                }
                Some(index) => {
                    let entry = &mut entries[index];
                    if is_hi {
                        entry.3 = edge.weight.or(entry.3);
                        entry.4 = merge_attrs(py, &entry.4, &edge.attributes)?;
                        entry.5.insert(0, edge.time.as_deref());
                        entry.6 = edge.key.clone().or(entry.6.take());
                        entry.7 = kept_types(edge.types, entry.7);
                    } else {
                        entry.3 = entry.3.or(edge.weight);
                        entry.4 = merge_attrs(py, &edge.attributes, &entry.4)?;
                        entry.5.push(edge.time.as_deref());
                        entry.6 = entry.6.take().or(edge.key.clone());
                        entry.7 = kept_types(entry.7, edge.types);
                    }
                }
            }
        }
    }
    let mut fresh_id = g1.next_edge_id_internal();
    for (mut id, source, target, weight, attributes, times, edge_key, types) in entries {
        if id == 0 {
            id = fresh_id;
            fresh_id += 1;
        }
        result.add_edge_rust(Edge {
            id,
            source,
            target,
            weight,
            time: merged_edge_time(py, id, &attributes, &times),
            key: edge_key,
            attributes,
            types,
        })?;
    }

    Ok(result)
}

/// Compute the union of two graphs.
///
/// Returns a new graph containing all nodes and edges from both graphs.
/// Nodes with the same ID are merged (G1's attributes take precedence).
/// Duplicate edges are not added.
///
/// # Arguments
/// * `g1` - First graph
/// * `g2` - Second graph
///
/// # Returns
/// A new graph that is the union of G1 and G2.
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_union(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compute union of directed and undirected graphs",
        ));
    }
    merge_graphs(py, g1, g2, false)
}

/// Compute the intersection of two graphs.
///
/// Returns a new graph containing only edges that exist in both graphs.
/// Nodes are included only if they are endpoints of common edges.
///
/// # Arguments
/// * `g1` - First graph
/// * `g2` - Second graph
///
/// # Returns
/// A new graph containing edges present in both G1 and G2.
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_intersection(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compute intersection of directed and undirected graphs",
        ));
    }

    let directed = g1.is_directed();
    let weighted = g1.is_weighted() || g2.is_weighted();

    let mut result = Graph::new_rust(directed, weighted);

    // G2's edges by key, for lookup and for their attributes
    let mut g2_edges: FxHashMap<(u64, u64), &Edge> = FxHashMap::default();
    for edge in g2.get_edges_internal() {
        g2_edges
            .entry(edge_key(edge.source, edge.target, directed))
            .or_insert(edge);
    }

    // Find edges present in both graphs (G1's values win; G2 fills in the rest)
    let mut nodes_to_add: FxHashSet<u64> = FxHashSet::default();
    let mut edges_to_add: Vec<Edge> = Vec::new();
    for edge in g1.get_edges_internal() {
        if let Some(other) = g2_edges.get(&edge_key(edge.source, edge.target, directed)) {
            nodes_to_add.insert(edge.source);
            nodes_to_add.insert(edge.target);
            let attributes = merge_attrs(py, &other.attributes, &edge.attributes)?;
            let times = [edge.time.as_deref(), other.time.as_deref()];
            edges_to_add.push(Edge {
                id: edge.id,
                source: edge.source,
                target: edge.target,
                weight: edge.weight.or(other.weight),
                time: merged_edge_time(py, edge.id, &attributes, &times),
                key: edge.key.clone(),
                attributes,
                types: kept_types(edge.types, other.types),
            });
        }
    }

    for node_id in sorted_ids(nodes_to_add) {
        result.add_node_rust(merged_node(py, node_id, g1, Some(g2))?)?;
    }
    for edge in edges_to_add {
        result.add_edge_rust(edge)?;
    }

    Ok(result)
}

/// Compute the difference of two graphs.
///
/// Returns a new graph containing edges that are in G1 but not in G2.
/// Nodes from G1 are preserved if they are endpoints of remaining edges.
///
/// # Arguments
/// * `g1` - First graph (base)
/// * `g2` - Second graph (to subtract)
///
/// # Returns
/// A new graph containing edges in G1 but not in G2.
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_difference(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compute difference of directed and undirected graphs",
        ));
    }

    let directed = g1.is_directed();
    let weighted = g1.is_weighted();

    let mut result = Graph::new_rust(directed, weighted);

    // Build set of edges in G2 for fast lookup
    let mut g2_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
    for edge in g2.get_edges_internal() {
        let key = edge_key(edge.source, edge.target, directed);
        g2_edges.insert(key);
    }

    // Find edges in G1 that are NOT in G2 (they keep all of G1's values)
    let mut nodes_to_add: FxHashSet<u64> = FxHashSet::default();
    let mut edges_to_add: Vec<Edge> = Vec::new();
    for edge in g1.get_edges_internal() {
        if !g2_edges.contains(&edge_key(edge.source, edge.target, directed)) {
            nodes_to_add.insert(edge.source);
            nodes_to_add.insert(edge.target);
            edges_to_add.push(Edge {
                id: edge.id,
                source: edge.source,
                target: edge.target,
                weight: edge.weight,
                attributes: copy_attrs(py, &edge.attributes)?,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            });
        }
    }

    for node_id in sorted_ids(nodes_to_add) {
        result.add_node_rust(merged_node(py, node_id, g1, None)?)?;
    }
    for edge in edges_to_add {
        result.add_edge_rust(edge)?;
    }

    Ok(result)
}

/// Compute the symmetric difference of two graphs.
///
/// Returns a new graph containing edges that are in exactly one of the two graphs.
/// Equivalent to (G1 - G2) ∪ (G2 - G1).
///
/// # Arguments
/// * `g1` - First graph
/// * `g2` - Second graph
///
/// # Returns
/// A new graph containing edges in G1 XOR G2.
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_symmetric_difference(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compute symmetric difference of directed and undirected graphs",
        ));
    }

    let directed = g1.is_directed();
    let weighted = g1.is_weighted() || g2.is_weighted();

    let mut result = Graph::new_rust(directed, weighted);

    // Build sets of edges for both graphs
    let mut g1_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
    let mut g2_edges: FxHashSet<(u64, u64)> = FxHashSet::default();

    for edge in g1.get_edges_internal() {
        let key = edge_key(edge.source, edge.target, directed);
        g1_edges.insert(key);
    }

    for edge in g2.get_edges_internal() {
        let key = edge_key(edge.source, edge.target, directed);
        g2_edges.insert(key);
    }

    // Edges in exactly one graph keep that graph's values
    let mut nodes_to_add: FxHashSet<u64> = FxHashSet::default();
    let mut edges_to_add: Vec<Edge> = Vec::new();
    // G1's edges keep their IDs; G2's get fresh IDs above every G1 ID (so an ID never names
    // a different edge than it does in G1)
    let mut fresh_id = g1.next_edge_id_internal();
    for (from_g1, g, other) in [(true, g1, &g2_edges), (false, g2, &g1_edges)] {
        for edge in g.get_edges_internal() {
            if !other.contains(&edge_key(edge.source, edge.target, directed)) {
                nodes_to_add.insert(edge.source);
                nodes_to_add.insert(edge.target);
                let id = if from_g1 {
                    edge.id
                } else {
                    fresh_id += 1;
                    fresh_id - 1
                };
                edges_to_add.push(Edge {
                    id,
                    source: edge.source,
                    target: edge.target,
                    weight: edge.weight,
                    attributes: copy_attrs(py, &edge.attributes)?,
                    types: edge.types,
                    time: edge.time.clone(),
                    key: edge.key.clone(),
                });
            }
        }
    }

    // Nodes: G1's label and attributes win, G2 fills in what G1 lacks
    for node_id in sorted_ids(nodes_to_add) {
        result.add_node_rust(merged_node(py, node_id, g1, Some(g2))?)?;
    }
    for edge in edges_to_add {
        result.add_edge_rust(edge)?;
    }

    Ok(result)
}

/// Compose two graphs (union with node merging).
///
/// Similar to union, but G2's node attributes/labels can override G1's.
/// This is useful when you want to merge updates from G2 into G1.
///
/// # Arguments
/// * `g1` - First graph (base)
/// * `g2` - Second graph (updates take precedence)
///
/// # Returns
/// A new graph that is the composition of G1 and G2.
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_compose(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compose directed and undirected graphs",
        ));
    }
    merge_graphs(py, g1, g2, true)
}

/// Disjoint union of two graphs.
///
/// Combines graphs by renumbering G2's nodes to avoid conflicts with G1.
/// The resulting graph has all nodes and edges from both, with no overlap.
///
/// # Arguments
/// * `g1` - First graph
/// * `g2` - Second graph
///
/// # Returns
/// A new graph that is the disjoint union of G1 and G2.
/// G2's nodes are renumbered starting after G1's maximum node ID.
/// If G2 nodes have labels that conflict with G1, G2's labels are suffixed with "_2".
///
/// # Errors
/// Returns an error if the graphs have different directedness.
#[pyfunction]
#[pyo3(signature = (g1, g2))]
pub fn graph_disjoint_union(py: Python<'_>, g1: &Graph, g2: &Graph) -> PyResult<Graph> {
    // Validate compatible graph types
    if g1.is_directed() != g2.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot compute disjoint union of directed and undirected graphs",
        ));
    }

    let directed = g1.is_directed();
    let weighted = g1.is_weighted() || g2.is_weighted();

    let mut result = Graph::new_rust(directed, weighted);

    // Collect all labels from G1 to detect conflicts (track labels in result)
    let mut used_labels: FxHashSet<String> = FxHashSet::default();
    for &node_id in g1.get_node_ids().iter() {
        if let Some(label) = g1.label_from_id(node_id).ok().flatten() {
            used_labels.insert(label);
        }
    }

    // Add all nodes from G1 as-is
    for &node_id in g1.get_node_ids().iter() {
        let label = g1.label_from_id(node_id).ok().flatten();
        let node = Node {
            id: node_id,
            label,
            attributes: copy_attrs(py, &node_attrs(g1, node_id))?,
            types: node_types(g1, node_id),
            time: node_time(g1, node_id).cloned().map(Box::new),
        };
        result.add_node_rust(node)?;
    }

    // Find the maximum node ID in G1 to offset G2
    let max_g1_id = g1.get_node_ids().iter().max().copied().unwrap_or(0);
    let offset = max_g1_id;

    // Build mapping from old G2 IDs to new IDs
    let mut g2_id_map: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
    for &old_id in g2.get_node_ids().iter() {
        let new_id = old_id + offset;
        g2_id_map.insert(old_id, new_id);

        // Get label from G2, and handle conflicts with used labels
        let original_label = g2.label_from_id(old_id).ok().flatten();
        let label = match original_label {
            Some(lbl) => {
                if used_labels.contains(&lbl) {
                    // Label conflicts, find a unique suffix
                    let mut suffix = 2;
                    let mut new_label = format!("{}_{}", lbl, suffix);
                    while used_labels.contains(&new_label) {
                        suffix += 1;
                        new_label = format!("{}_{}", lbl, suffix);
                    }
                    used_labels.insert(new_label.clone());
                    Some(new_label)
                } else {
                    used_labels.insert(lbl.clone());
                    Some(lbl)
                }
            }
            None => None,
        };
        let node = Node {
            id: new_id,
            label,
            attributes: copy_attrs(py, &node_attrs(g2, old_id))?,
            types: node_types(g2, old_id),
            time: node_time(g2, old_id).cloned().map(Box::new),
        };
        result.add_node_rust(node)?;
    }

    // Add all edges from G1
    for edge in g1.get_edges_internal() {
        let new_edge = Edge {
            id: 0,
            source: edge.source,
            target: edge.target,
            weight: edge.weight,
            attributes: copy_attrs(py, &edge.attributes)?,
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        };
        result.add_edge_rust(new_edge)?;
    }

    // Add all edges from G2 with remapped node IDs
    for edge in g2.get_edges_internal() {
        let new_source = g2_id_map[&edge.source];
        let new_target = g2_id_map[&edge.target];
        let new_edge = Edge {
            id: 0,
            source: new_source,
            target: new_target,
            weight: edge.weight,
            attributes: copy_attrs(py, &edge.attributes)?,
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        };
        result.add_edge_rust(new_edge)?;
    }

    Ok(result)
}

/// Compute the transitive closure of a directed graph.
///
/// The transitive closure is a graph where there is an edge (u, v) if and only if
/// there is a path from u to v in the original graph. Uses a BFS-based approach
/// from each node to find all reachable nodes.
///
/// With `rel`, only the edges whose `rel` attribute is `rel` are followed: every edge of the
/// graph is kept as it is, and an edge with that `rel` is added for each pair the closure joins
/// that no edge of that `rel` joins already.
///
/// # Arguments
/// * `graph` - The input directed graph
/// * `rel` - The relationship to close over, or `None` for every edge
///
/// # Returns
/// A new directed graph representing the transitive closure.
///
/// # Errors
/// Returns an error if the graph is not directed.
///
/// # Time Complexity
/// O(V * (V + E)) where V is the number of vertices and E is the number of edges.
#[pyfunction]
#[pyo3(signature = (graph, rel=None))]
pub fn transitive_closure(graph: &Graph, rel: Option<String>) -> PyResult<Graph> {
    // Validate directed graph
    if !graph.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "transitive_closure() only works on directed graphs",
        ));
    }

    let mut result = Graph::new_rust(true, false);

    // Map old node IDs to new node IDs
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add all nodes
    // Renumber in ascending original-ID order (not hash order), so contiguous IDs
    // come out unchanged.
    let mut originals: Vec<&Node> = graph.get_nodes().values().collect();
    originals.sort_unstable_by_key(|n| n.id);
    for node in originals {
        let new_node = Node {
            id: 0, // Auto-assign
            label: node.label.clone(),
            attributes: copy_attrs_gil(&node.attributes)?,
            types: node.types,
            time: node.time.clone(),
        };
        let new_id = result.add_node_rust(new_node)?;
        node_map.insert(node.id, new_id);
    }

    if let Some(rel) = rel {
        return closure_of_rel(graph, &rel, result, &node_map);
    }

    let adj_list = graph.get_adjacency_list();
    let node_ids: Vec<u64> = graph.get_node_ids();
    // The first arc between each ordered pair, whose attributes the closure keeps
    let mut arcs: FxHashMap<(u64, u64), &Edge> = FxHashMap::default();
    for e in graph.get_edges_internal() {
        arcs.entry((e.source, e.target)).or_insert(e);
    }

    // For each node, find all reachable nodes using BFS
    for &source in &node_ids {
        let mut visited: FxHashSet<u64> = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();

        // Start BFS from source's neighbors (not source itself for self-loops handling)
        if let Some(neighbors) = adj_list.get(&source) {
            for &neighbor in neighbors {
                if !visited.contains(&neighbor) {
                    visited.insert(neighbor);
                    queue.push_back(neighbor);
                }
            }
        }

        // BFS to find all reachable nodes
        while let Some(current) = queue.pop_front() {
            if let Some(neighbors) = adj_list.get(&current) {
                for &neighbor in neighbors {
                    if !visited.contains(&neighbor) {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        // Add edges from source to all reachable nodes. Arcs that already existed
        // keep their attributes; arcs the closure adds have none.
        let new_source = node_map[&source];
        for &target in &visited {
            let new_target = node_map[&target];
            let original = arcs.get(&(source, target));
            let edge = Edge {
                id: 0,
                source: new_source,
                target: new_target,
                weight: None,
                attributes: match original {
                    Some(e) => copy_attrs_gil(&e.attributes)?,
                    None => None,
                },
                types: original.map_or(0, |e| e.types),
                time: original.and_then(|e| e.time.clone()),
                key: original.and_then(|e| e.key.clone()),
            };
            result.add_edge_rust(edge)?;
        }
    }

    Ok(result)
}

/// The nodes reachable from `source` along the arcs of `adj` (`source` itself only through a
/// cycle back to it).
fn reachable(adj: &FxHashMap<u64, Vec<u64>>, source: u64) -> FxHashSet<u64> {
    let mut visited: FxHashSet<u64> = FxHashSet::default();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(source);
    while let Some(current) = queue.pop_front() {
        if let Some(neighbors) = adj.get(&current) {
            for &neighbor in neighbors {
                if visited.insert(neighbor) {
                    queue.push_back(neighbor);
                }
            }
        }
    }
    visited
}

/// The closure of the edges of one `rel`: every edge kept as it is (its weight, attributes, time
/// and key), and an edge of the `rel` added for each pair joined by a path of them and by no
/// edge of the `rel`.
fn closure_of_rel(
    graph: &Graph,
    rel: &str,
    mut result: Graph,
    node_map: &FxHashMap<u64, u64>,
) -> PyResult<Graph> {
    let mut adj: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
    let mut joined: FxHashSet<(u64, u64)> = FxHashSet::default();
    Python::with_gil(|py| -> PyResult<()> {
        for e in graph.get_edges_internal() {
            let is_rel = match &e.attributes {
                Some(attrs) => match attrs.bind(py).get_item("rel")? {
                    Some(value) => value.extract::<String>().is_ok_and(|v| v == rel),
                    None => false,
                },
                None => false,
            };
            if is_rel {
                adj.entry(e.source).or_default().push(e.target);
                joined.insert((e.source, e.target));
            }
        }
        Ok(())
    })?;

    for e in graph.get_edges_internal() {
        result.add_edge_rust(Edge {
            id: 0,
            source: node_map[&e.source],
            target: node_map[&e.target],
            weight: e.weight,
            attributes: copy_attrs_gil(&e.attributes)?,
            types: e.types,
            time: e.time.clone(),
            key: e.key.clone(),
        })?;
    }

    let mut sources: Vec<u64> = adj.keys().copied().collect();
    sources.sort_unstable();
    for source in sources {
        let mut targets: Vec<u64> = reachable(&adj, source)
            .into_iter()
            .filter(|&target| !joined.contains(&(source, target)))
            .collect();
        targets.sort_unstable();
        for target in targets {
            let attributes = Python::with_gil(|py| -> PyResult<Py<PyDict>> {
                let attrs = PyDict::new(py);
                attrs.set_item("rel", rel)?;
                Ok(attrs.unbind())
            })?;
            result.add_edge_rust(Edge {
                id: 0,
                source: node_map[&source],
                target: node_map[&target],
                weight: None,
                attributes: Some(attributes),
                types: 0,
                time: None,
                key: None,
            })?;
        }
    }

    Ok(result)
}

/// Compute the transitive reduction of a directed acyclic graph (DAG).
///
/// The transitive reduction is the minimal graph that has the same transitive closure
/// as the original graph. In other words, it removes redundant edges while preserving
/// all reachability relationships.
///
/// # Arguments
/// * `graph` - The input directed acyclic graph (DAG)
///
/// # Returns
/// A new directed graph representing the transitive reduction.
///
/// # Errors
/// Returns an error if the graph is not directed or contains cycles.
///
/// # Algorithm
/// Uses topological sort followed by edge analysis. For each edge (u, v), we check if
/// there's an alternate path from u to v that doesn't use the edge directly. If so,
/// the edge is redundant and removed.
///
/// # Time Complexity
/// O(V * E) where V is the number of vertices and E is the number of edges.
#[pyfunction]
pub fn transitive_reduction(graph: &Graph) -> PyResult<Graph> {
    // Validate directed graph
    if !graph.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "transitive_reduction() only works on directed graphs",
        ));
    }

    // Verify it's a DAG by attempting topological sort
    let topo_order = graph.get_topological_sort_order()?;

    let mut result = Graph::new_rust(true, false);

    // Map old node IDs to new node IDs
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add all nodes
    // Renumber in ascending original-ID order (not hash order), so contiguous IDs
    // come out unchanged.
    let mut originals: Vec<&Node> = graph.get_nodes().values().collect();
    originals.sort_unstable_by_key(|n| n.id);
    for node in originals {
        let new_node = Node {
            id: 0, // Auto-assign
            label: node.label.clone(),
            attributes: copy_attrs_gil(&node.attributes)?,
            types: node.types,
            time: node.time.clone(),
        };
        let new_id = result.add_node_rust(new_node)?;
        node_map.insert(node.id, new_id);
    }

    // Build position map from topological order (for efficient path checking)
    let mut topo_pos: FxHashMap<u64, usize> = FxHashMap::default();
    for (pos, &node_id) in topo_order.iter().enumerate() {
        topo_pos.insert(node_id, pos);
    }

    let adj_list = graph.get_adjacency_list();

    // For each edge (u, v), check if there's an alternate path from u to v
    // An edge is redundant if v is reachable from u through other edges
    for edge in graph.get_edges_internal() {
        let u = edge.source;
        let v = edge.target;

        // Check if v is reachable from u without using the direct edge
        // We do a BFS from u's other successors to see if we can reach v
        let mut reachable_without_direct = false;

        if let Some(u_neighbors) = adj_list.get(&u) {
            // Get neighbors other than v
            let other_neighbors: Vec<u64> =
                u_neighbors.iter().filter(|&&n| n != v).copied().collect();

            if !other_neighbors.is_empty() {
                // BFS to see if v is reachable
                let mut visited: FxHashSet<u64> = FxHashSet::default();
                let mut queue = std::collections::VecDeque::new();

                for &neighbor in &other_neighbors {
                    visited.insert(neighbor);
                    queue.push_back(neighbor);
                }

                while let Some(current) = queue.pop_front() {
                    if current == v {
                        reachable_without_direct = true;
                        break;
                    }
                    if let Some(neighbors) = adj_list.get(&current) {
                        for &neighbor in neighbors {
                            if !visited.contains(&neighbor) {
                                visited.insert(neighbor);
                                queue.push_back(neighbor);
                            }
                        }
                    }
                }
            }
        }

        // Keep the edge only if v is NOT reachable without the direct edge
        if !reachable_without_direct {
            let new_edge = Edge {
                id: 0,
                source: node_map[&u],
                target: node_map[&v],
                weight: edge.weight,
                attributes: copy_attrs_gil(&edge.attributes)?,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            result.add_edge_rust(new_edge)?;
        }
    }

    Ok(result)
}

/// Extract an induced subgraph containing the specified nodes.
///
/// Returns a new graph containing only the specified nodes and all edges
/// between them (the induced subgraph). Node labels and edge weights are preserved.
///
/// # Arguments
/// * `graph` - The input graph
/// * `nodes` - List of node IDs to include in the subgraph
///
/// # Returns
/// A new graph containing only the specified nodes and edges between them.
///
/// # Errors
/// Returns an error if any node ID is not found in the graph.
#[pyfunction]
#[pyo3(signature = (graph, nodes))]
pub fn subgraph(graph: &Graph, nodes: Vec<u64>) -> PyResult<Graph> {
    // Create a set for efficient lookup
    let node_set: FxHashSet<u64> = nodes.iter().copied().collect();

    // Validate all nodes exist
    for &node_id in &nodes {
        if !graph.get_nodes().contains_key(&node_id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node with ID {} not found in graph",
                node_id
            )));
        }
    }

    // Create new graph with same directedness and weightedness
    let mut result = Graph::new_rust(graph.is_directed(), graph.is_weighted());

    // Map old node IDs to new node IDs
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add nodes to the new graph in ascending ID order (so the result doesn't depend on
    // the order the IDs were passed in), keeping their IDs
    let mut ordered: Vec<u64> = nodes.clone();
    ordered.sort_unstable();
    ordered.dedup();
    for &node_id in &ordered {
        if let Some(node) = graph.get_nodes().get(&node_id) {
            let new_node = Node {
                id: node_id, // original ID kept
                label: node.label.clone(),
                attributes: copy_attrs_gil(&node.attributes)?,
                types: node.types,
                time: node.time.clone(),
            };
            let new_id = result.add_node_rust(new_node)?;
            node_map.insert(node_id, new_id);
        }
    }

    // Add edges where both endpoints are in the node set
    for edge in graph.get_edges_internal() {
        if node_set.contains(&edge.source) && node_set.contains(&edge.target) {
            if let (Some(&new_source), Some(&new_target)) =
                (node_map.get(&edge.source), node_map.get(&edge.target))
            {
                let new_edge = Edge {
                    id: edge.id, // original ID kept
                    source: new_source,
                    target: new_target,
                    weight: edge.weight,
                    attributes: copy_attrs_gil(&edge.attributes)?,
                    types: edge.types,
                    time: edge.time.clone(),
                    key: edge.key.clone(),
                };
                result.add_edge_rust(new_edge)?;
            }
        }
    }

    Ok(result)
}

/// Extract a subgraph containing the specified edges and their endpoint nodes.
///
/// Returns a new graph containing only the specified edges and the nodes
/// that are endpoints of those edges. Node labels and edge weights are preserved.
///
/// # Arguments
/// * `graph` - The input graph
/// * `edges` - List of edge IDs to include in the subgraph
///
/// # Returns
/// A new graph containing only the specified edges and their endpoint nodes.
///
/// # Errors
/// Returns an error if any edge ID is not found in the graph.
#[pyfunction]
#[pyo3(signature = (graph, edges))]
pub fn edge_subgraph(graph: &Graph, edges: Vec<u64>) -> PyResult<Graph> {
    // Create a set for efficient lookup
    let edge_set: FxHashSet<u64> = edges.iter().copied().collect();

    // Collect all nodes that are endpoints of the selected edges
    let mut node_ids: FxHashSet<u64> = FxHashSet::default();

    // Validate edges and collect endpoint nodes, with the ends of the selected edges found in
    // one pass over the edge list
    let ends: FxHashMap<u64, (u64, u64)> = graph
        .get_edges_internal()
        .iter()
        .filter(|edge| edge_set.contains(&edge.id))
        .map(|edge| (edge.id, (edge.source, edge.target)))
        .collect();
    for &edge_id in &edges {
        let Some(&(source, target)) = ends.get(&edge_id) else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Edge with ID {} not found in graph",
                edge_id
            )));
        };
        node_ids.insert(source);
        node_ids.insert(target);
    }

    // Create new graph with same directedness and weightedness
    let mut result = Graph::new_rust(graph.is_directed(), graph.is_weighted());

    // Map old node IDs to new node IDs
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add nodes to the new graph in ascending ID order (not hash order), keeping their IDs
    let mut node_ids: Vec<u64> = node_ids.into_iter().collect();
    node_ids.sort_unstable();
    for &node_id in &node_ids {
        if let Some(node) = graph.get_nodes().get(&node_id) {
            let new_node = Node {
                id: node_id, // original ID kept
                label: node.label.clone(),
                attributes: copy_attrs_gil(&node.attributes)?,
                types: node.types,
                time: node.time.clone(),
            };
            let new_id = result.add_node_rust(new_node)?;
            node_map.insert(node_id, new_id);
        }
    }

    // Add only the selected edges
    for edge in graph.get_edges_internal() {
        if edge_set.contains(&edge.id) {
            if let (Some(&new_source), Some(&new_target)) =
                (node_map.get(&edge.source), node_map.get(&edge.target))
            {
                let new_edge = Edge {
                    id: edge.id, // original ID kept
                    source: new_source,
                    target: new_target,
                    weight: edge.weight,
                    attributes: copy_attrs_gil(&edge.attributes)?,
                    types: edge.types,
                    time: edge.time.clone(),
                    key: edge.key.clone(),
                };
                result.add_edge_rust(new_edge)?;
            }
        }
    }

    Ok(result)
}

/// Convert a graph to an adjacency matrix representation.
///
/// Returns a tuple of (matrix, node_ids) where:
/// - matrix is a 2D Vec of f64 values
/// - node_ids is the list of node IDs in the order they appear in the matrix
///
/// For unweighted graphs, entries are 1.0 (edge) or 0.0 (no edge).
/// For weighted graphs, entries are the edge weights (0.0 for no edge).
///
/// # Arguments
/// * `graph` - The graph to convert
/// * `weight` - Optional weight attribute to use (None = use default weight or 1.0)
/// * `nonedge` - Value to use for non-edges (default 0.0)
///
/// # Returns
/// A tuple of (Vec<Vec<f64>>, Vec<u64>) representing (matrix, node_order)
#[pyfunction]
#[pyo3(signature = (graph, weight=None, nonedge=0.0))]
pub fn to_adjacency_matrix(
    graph: &Graph,
    weight: Option<String>,
    nonedge: f64,
) -> PyResult<(Vec<Vec<f64>>, Vec<u64>)> {
    let node_ids = graph.get_node_ids();
    let n = node_ids.len();

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    // Create node_id to index mapping
    let node_to_idx: FxHashMap<u64, usize> = node_ids
        .iter()
        .enumerate()
        .map(|(idx, &node_id)| (node_id, idx))
        .collect();

    // Initialize matrix with nonedge value
    let mut matrix: Vec<Vec<f64>> = vec![vec![nonedge; n]; n];

    // Fill in edge values
    for edge in graph.get_edges_internal() {
        if let (Some(&i), Some(&j)) = (node_to_idx.get(&edge.source), node_to_idx.get(&edge.target))
        {
            // Determine edge value
            let value = if weight.is_some() || graph.is_weighted() {
                edge.weight.unwrap_or(1.0)
            } else {
                1.0
            };

            matrix[i][j] = value;

            // For undirected graphs, also set the symmetric entry
            if !graph.is_directed() && i != j {
                matrix[j][i] = value;
            }
        }
    }

    Ok((matrix, node_ids))
}

/// Create a graph from an adjacency matrix.
///
/// The matrix should be a 2D list where matrix[i][j] represents the edge
/// from node i to node j. Non-zero values create edges.
///
/// # Arguments
/// * `matrix` - 2D adjacency matrix as Vec<Vec<f64>>
/// * `node_labels` - Optional list of labels for nodes (same length as matrix dimension)
/// * `directed` - Whether to create a directed graph (default: False)
/// * `weighted` - Whether to use matrix values as edge weights (default: True if any value != 0 or 1)
///
/// # Returns
/// A new Graph created from the matrix.
///
/// # Errors
/// Returns an error if the matrix is not square or if node_labels length doesn't match.
#[pyfunction]
#[pyo3(signature = (matrix, node_labels=None, directed=false, weighted=None))]
pub fn from_adjacency_matrix(
    matrix: Vec<Vec<f64>>,
    node_labels: Option<Vec<String>>,
    directed: bool,
    weighted: Option<bool>,
) -> PyResult<Graph> {
    let n = matrix.len();

    // Handle empty matrix
    if n == 0 {
        return Ok(Graph::new_rust(directed, weighted.unwrap_or(false)));
    }

    // Validate square matrix
    for (i, row) in matrix.iter().enumerate() {
        if row.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Matrix is not square: row {} has {} elements, expected {}",
                i,
                row.len(),
                n
            )));
        }
    }

    // Validate node_labels length if provided
    if let Some(ref labels) = node_labels {
        if labels.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "node_labels length ({}) must match matrix dimension ({})",
                labels.len(),
                n
            )));
        }
    }

    // Determine if graph should be weighted
    // If not explicitly specified, check if any value is not 0 or 1
    let is_weighted = weighted.unwrap_or_else(|| {
        matrix.iter().any(|row| {
            row.iter()
                .any(|&val| val != 0.0 && val != 1.0 && val != -0.0)
        })
    });

    // Create the graph
    let mut graph = Graph::new_rust(directed, is_weighted);

    // Add nodes
    let mut node_ids: Vec<u64> = Vec::with_capacity(n);
    for i in 0..n {
        let label = node_labels.as_ref().map(|labels| labels[i].clone());
        let node = Node {
            id: 0,
            label,
            attributes: None,
            types: 0,
            time: None,
        };
        let node_id = graph.add_node_rust(node)?;
        node_ids.push(node_id);
    }

    // Add edges
    // For undirected graphs, only process upper triangle to avoid duplicates
    for i in 0..n {
        let j_start = if directed { 0 } else { i };
        for j in j_start..n {
            let value = matrix[i][j];

            // Skip zero values (no edge)
            if value == 0.0 || value == -0.0 {
                continue;
            }

            // For undirected graphs, check if we need to handle symmetric entry
            if !directed && i != j {
                // Use the value from the upper triangle
                // (in case of asymmetric input, this is the canonical choice)
            }

            let weight = if is_weighted { Some(value) } else { None };

            let edge = Edge {
                id: 0,
                source: node_ids[i],
                target: node_ids[j],
                weight,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            };
            graph.add_edge_rust(edge)?;
        }
    }

    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_triangle() -> Graph {
        let mut g = Graph::new_rust(false, false);
        g.add_node_rust(Node {
            id: 1,
            label: Some("A".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_node_rust(Node {
            id: 2,
            label: Some("B".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_node_rust(Node {
            id: 3,
            label: Some("C".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 1,
            target: 2,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 2,
            target: 3,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 3,
            target: 1,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g
    }

    fn create_square() -> Graph {
        let mut g = Graph::new_rust(false, false);
        g.add_node_rust(Node {
            id: 1,
            label: Some("A".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_node_rust(Node {
            id: 2,
            label: Some("B".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_node_rust(Node {
            id: 3,
            label: Some("C".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_node_rust(Node {
            id: 4,
            label: Some("D".to_string()),
            attributes: None,
            types: 0,
            time: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 1,
            target: 2,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 2,
            target: 3,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 3,
            target: 4,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g.add_edge_rust(Edge {
            id: 0,
            source: 4,
            target: 1,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap();
        g
    }

    #[test]
    fn test_union_basic() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = create_triangle();
            let g2 = create_square();

            let result = graph_union(py, &g1, &g2).unwrap();

            // Should have 4 nodes (1,2,3 from both, 4 from square)
            assert_eq!(result.num_nodes(), 4);
            // Triangle has 3 edges, square has 4, but edges 1-2 and 2-3 are shared
            // So total = 3 + 4 - 2 = 5 edges
            assert_eq!(result.num_edges(), 5);
        });
    }

    #[test]
    fn test_intersection_basic() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = create_triangle();
            let g2 = create_square();

            let result = graph_intersection(py, &g1, &g2).unwrap();

            // Shared edges are 1-2 and 2-3
            assert_eq!(result.num_edges(), 2);
            // Nodes are 1, 2, 3 (endpoints of shared edges)
            assert_eq!(result.num_nodes(), 3);
        });
    }

    #[test]
    fn test_difference_basic() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = create_triangle();
            let g2 = create_square();

            let result = graph_difference(py, &g1, &g2).unwrap();

            // Triangle has edges: 1-2, 2-3, 3-1
            // Square has edges: 1-2, 2-3, 3-4, 4-1
            // Difference: 3-1 only (1 edge)
            assert_eq!(result.num_edges(), 1);
        });
    }

    #[test]
    fn test_symmetric_difference_basic() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = create_triangle();
            let g2 = create_square();

            let result = graph_symmetric_difference(py, &g1, &g2).unwrap();

            // Triangle: 1-2, 2-3, 3-1
            // Square: 1-2, 2-3, 3-4, 4-1
            // XOR: 3-1, 3-4, 4-1 (3 edges)
            assert_eq!(result.num_edges(), 3);
        });
    }

    #[test]
    fn test_disjoint_union_basic() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = create_triangle();
            let g2 = create_triangle();

            let result = graph_disjoint_union(py, &g1, &g2).unwrap();

            // Should have 6 nodes (3 + 3, no overlap)
            assert_eq!(result.num_nodes(), 6);
            // Should have 6 edges (3 + 3)
            assert_eq!(result.num_edges(), 6);
        });
    }

    #[test]
    fn test_directed_graphs() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mut g1 = Graph::new_rust(true, false);
            g1.add_node_rust(Node {
                id: 1,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
            g1.add_node_rust(Node {
                id: 2,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
            g1.add_edge_rust(Edge {
                id: 0,
                source: 1,
                target: 2,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            })
            .unwrap();

            let mut g2 = Graph::new_rust(true, false);
            g2.add_node_rust(Node {
                id: 1,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
            g2.add_node_rust(Node {
                id: 2,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
            g2.add_edge_rust(Edge {
                id: 0,
                source: 2,
                target: 1,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            })
            .unwrap();

            // Union should have both directed edges
            let union = graph_union(py, &g1, &g2).unwrap();
            assert_eq!(union.num_edges(), 2);

            // Intersection: directed 1->2 and 2->1 are different, so no intersection
            let intersection = graph_intersection(py, &g1, &g2).unwrap();
            assert_eq!(intersection.num_edges(), 0);
        });
    }

    #[test]
    fn test_incompatible_directedness() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let g1 = Graph::new_rust(true, false);
            let g2 = Graph::new_rust(false, false);

            assert!(graph_union(py, &g1, &g2).is_err());
            assert!(graph_intersection(py, &g1, &g2).is_err());
            assert!(graph_difference(py, &g1, &g2).is_err());
            assert!(graph_symmetric_difference(py, &g1, &g2).is_err());
        });
    }
}
