//! Graph structure and decomposition algorithms

use crate::graph::{Edge, Graph};
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// Compute the k-core of the graph.
///
/// The k-core is the maximal subgraph where all nodes have degree >= k: the nodes whose
/// coreness is at least k, with the edges among them. Degrees count every edge end, so on a
/// directed graph both in- and out-edges (as `get_coreness()`, `k_shell()` and NetworkX's
/// `k_core` count them). Coreness comes in one O(n + m) pass instead of peeling node by node.
///
/// # Arguments
/// * `graph` - The input graph
/// * `k` - The minimum degree
///
/// # Returns
/// A new graph containing only the k-core nodes and edges
#[pyfunction]
pub fn k_core(graph: &Graph, k: usize) -> PyResult<Graph> {
    let coreness = graph.get_coreness();

    let mut core_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Nodes with coreness >= k, in ID order
    for node_id in graph.sorted_node_ids() {
        if coreness.get(&node_id).is_some_and(|&c| c >= k) {
            if let Some(node) = graph.get_node(node_id) {
                let new_node = node.clone(); // same ID, label and (copied) attributes
                let new_id = core_graph.add_node_rust(new_node)?;
                node_map.insert(node_id, new_id);
            }
        }
    }

    // Edges among them
    for edge in graph.get_edges_internal() {
        if let (Some(&new_source), Some(&new_target)) =
            (node_map.get(&edge.source), node_map.get(&edge.target))
        {
            let new_edge = Edge {
                id: edge.id,
                source: new_source,
                target: new_target,
                weight: edge.weight,
                attributes: edge.clone().attributes,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            core_graph.add_edge_rust(new_edge)?;
        }
    }

    Ok(core_graph)
}

/// Compute the k-shell of the graph.
///
/// The k-shell is the set of nodes with coreness exactly equal to k.
///
/// # Arguments
/// * `graph` - The input graph
/// * `k` - The coreness value
///
/// # Returns
/// A new graph containing only the k-shell nodes and their connecting edges
#[pyfunction]
pub fn k_shell(graph: &Graph, k: usize) -> PyResult<Graph> {
    let coreness = graph.get_coreness();

    let mut shell_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add nodes with coreness == k
    for (node_id, &core_value) in coreness.iter() {
        if core_value == k {
            if let Some(node) = graph.get_node(*node_id) {
                let new_node = node.clone(); // same ID, label and (copied) attributes
                let new_id = shell_graph.add_node_rust(new_node)?;
                node_map.insert(*node_id, new_id);
            }
        }
    }

    // Add edges between k-shell nodes
    for edge in graph.get_edges_internal() {
        if let (Some(&new_source), Some(&new_target)) =
            (node_map.get(&edge.source), node_map.get(&edge.target))
        {
            let new_edge = Edge {
                id: edge.id,
                source: new_source,
                target: new_target,
                weight: edge.weight,
                attributes: edge.clone().attributes,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            shell_graph.add_edge_rust(new_edge)?;
        }
    }

    Ok(shell_graph)
}

/// Compute the k-crust of the graph.
///
/// The k-crust is the set of nodes with coreness <= k.
///
/// # Arguments
/// * `graph` - The input graph
/// * `k` - The maximum coreness value
///
/// # Returns
/// A new graph containing only the k-crust nodes and their connecting edges
#[pyfunction]
pub fn k_crust(graph: &Graph, k: usize) -> PyResult<Graph> {
    let coreness = graph.get_coreness();

    let mut crust_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add nodes with coreness <= k
    for (node_id, &core_value) in coreness.iter() {
        if core_value <= k {
            if let Some(node) = graph.get_node(*node_id) {
                let new_node = node.clone(); // same ID, label and (copied) attributes
                let new_id = crust_graph.add_node_rust(new_node)?;
                node_map.insert(*node_id, new_id);
            }
        }
    }

    // Add edges between k-crust nodes
    for edge in graph.get_edges_internal() {
        if let (Some(&new_source), Some(&new_target)) =
            (node_map.get(&edge.source), node_map.get(&edge.target))
        {
            let new_edge = Edge {
                id: edge.id,
                source: new_source,
                target: new_target,
                weight: edge.weight,
                attributes: edge.clone().attributes,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            crust_graph.add_edge_rust(new_edge)?;
        }
    }

    Ok(crust_graph)
}

/// Compute the k-truss of the graph.
///
/// The k-truss is the maximal subgraph where every edge is part of at least (k-2) triangles.
///
/// # Arguments
/// * `graph` - The input graph
/// * `k` - The minimum number of triangles + 2
///
/// # Returns
/// A new graph containing only the k-truss edges and their endpoints
#[pyfunction]
pub fn k_truss(graph: &Graph, k: usize) -> PyResult<Graph> {
    if k < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "k must be at least 3 for k-truss",
        ));
    }

    let min_triangles = k - 2;

    // Start with a copy of the graph
    let mut truss_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add all nodes
    for node in graph.get_nodes().values() {
        let new_node = node.clone(); // same ID, label and (copied) attributes
        let new_id = truss_graph.add_node_rust(new_node)?;
        node_map.insert(node.id, new_id);
    }

    // Add all edges
    for edge in graph.get_edges_internal() {
        if let (Some(&new_source), Some(&new_target)) =
            (node_map.get(&edge.source), node_map.get(&edge.target))
        {
            let new_edge = Edge {
                id: edge.id,
                source: new_source,
                target: new_target,
                weight: edge.weight,
                attributes: edge.clone().attributes,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            truss_graph.add_edge_rust(new_edge)?;
        }
    }

    // An edge's support is the number of nodes in both its ends' adjacency lists, so parallel
    // edges (and, undirected, the two ways round) share it and are removed together. Peel off
    // node pairs with support < k - 2 until none is left: supports only fall, so the order
    // doesn't change the result, and each removal only updates the pairs at the end whose
    // list loses the other
    let directed = truss_graph.is_directed();
    let key = |s: u64, t: u64| if directed || s <= t { (s, t) } else { (t, s) };
    let mut nbrs: FxHashMap<u64, FxHashSet<u64>> = truss_graph
        .get_adjacency_list()
        .iter()
        .map(|(&v, list)| (v, list.iter().copied().collect()))
        .collect();
    let empty = FxHashSet::default();
    let mut support: FxHashMap<(u64, u64), usize> = FxHashMap::default();
    let mut pairs_at: FxHashMap<u64, Vec<(u64, u64)>> = FxHashMap::default();
    for edge in truss_graph.get_edges_internal() {
        let pair = key(edge.source, edge.target);
        if support.contains_key(&pair) {
            continue;
        }
        let a = nbrs.get(&pair.0).unwrap_or(&empty);
        let b = nbrs.get(&pair.1).unwrap_or(&empty);
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        support.insert(pair, small.iter().filter(|v| large.contains(v)).count());
        pairs_at.entry(pair.0).or_default().push(pair);
        if pair.1 != pair.0 {
            pairs_at.entry(pair.1).or_default().push(pair);
        }
    }
    let mut doomed: FxHashSet<(u64, u64)> = FxHashSet::default();
    let mut queue: Vec<(u64, u64)> = Vec::new();
    for (&pair, &count) in &support {
        if count < min_triangles {
            doomed.insert(pair);
            queue.push(pair);
        }
    }
    while let Some((s, t)) = queue.pop() {
        // (node whose list loses an entry, the entry)
        let mut drops = vec![(s, t)];
        if !directed && s != t {
            drops.push((t, s));
        }
        for (node, gone) in drops {
            for &pair in pairs_at.get(&node).map_or(&[][..], Vec::as_slice) {
                if doomed.contains(&pair) {
                    continue;
                }
                let other = if pair.0 == node { pair.1 } else { pair.0 };
                if !nbrs.get(&other).is_some_and(|n| n.contains(&gone)) {
                    continue;
                }
                if let Some(count) = support.get_mut(&pair) {
                    *count -= 1;
                    if *count < min_triangles {
                        doomed.insert(pair);
                        queue.push(pair);
                    }
                }
            }
            if let Some(n) = nbrs.get_mut(&node) {
                n.remove(&gone);
            }
        }
    }
    let edges_to_remove: FxHashSet<u64> = truss_graph
        .get_edges_internal()
        .iter()
        .filter(|edge| doomed.contains(&key(edge.source, edge.target)))
        .map(|edge| edge.id)
        .collect();
    truss_graph.remove_edges_rust(&edges_to_remove);

    // Remove isolated nodes (nodes with no edges)
    let nodes_to_remove: FxHashSet<u64> = truss_graph
        .get_nodes()
        .keys()
        .copied()
        .filter(|&node_id| truss_graph.degree_rust(node_id) == 0)
        .collect();
    truss_graph.remove_nodes_rust(&nodes_to_remove);

    Ok(truss_graph)
}

/// Compute the k-corona of the graph.
///
/// The k-corona is the subgraph induced by nodes in the k-core that have
/// exactly k neighbors in the k-core. These are the "boundary" nodes of the
/// k-core that would be removed if we computed the (k+1)-core.
///
/// # Arguments
/// * `graph` - The input graph
/// * `k` - The core number
///
/// # Returns
/// A new graph containing only the k-corona nodes and their connecting edges
#[pyfunction]
pub fn k_corona(graph: &Graph, k: usize) -> PyResult<Graph> {
    let coreness = graph.get_coreness();

    // First, identify nodes in the k-core (coreness >= k)
    let k_core_nodes: FxHashSet<u64> = coreness
        .iter()
        .filter(|(_, &core_val)| core_val >= k)
        .map(|(&node_id, _)| node_id)
        .collect();

    // Find nodes in k-core with exactly k neighbors in the k-core
    let mut corona_nodes: FxHashSet<u64> = FxHashSet::default();

    for &node_id in &k_core_nodes {
        // Count neighbors that are also in the k-core
        let k_core_neighbor_count = graph
            .get_adjacency_list()
            .get(&node_id)
            .map(|neighbors| {
                neighbors
                    .iter()
                    .filter(|&n| k_core_nodes.contains(n))
                    .count()
            })
            .unwrap_or(0);

        // Node is in k-corona if it has exactly k neighbors in the k-core
        if k_core_neighbor_count == k {
            corona_nodes.insert(node_id);
        }
    }

    // Build the corona subgraph
    let mut corona_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut node_map: FxHashMap<u64, u64> = FxHashMap::default();

    // Add corona nodes
    for &node_id in &corona_nodes {
        if let Some(node) = graph.get_node(node_id) {
            let new_node = node.clone(); // same ID, label and (copied) attributes
            let new_id = corona_graph.add_node_rust(new_node)?;
            node_map.insert(node_id, new_id);
        }
    }

    // Add edges between corona nodes
    for edge in graph.get_edges_internal() {
        if let (Some(&new_source), Some(&new_target)) =
            (node_map.get(&edge.source), node_map.get(&edge.target))
        {
            let new_edge = Edge {
                id: edge.id,
                source: new_source,
                target: new_target,
                weight: edge.weight,
                attributes: edge.clone().attributes,
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            };
            corona_graph.add_edge_rust(new_edge)?;
        }
    }

    Ok(corona_graph)
}
