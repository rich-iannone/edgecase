//! Cycle detection algorithms
//!
//! This module provides various cycle detection and enumeration algorithms:
//!
//! - `simple_cycles`: Find all simple cycles in a graph (directed or undirected)
//! - `cycle_basis`: Find a fundamental cycle basis of an undirected graph
//! - `minimum_cycle_basis`: Find a minimum weight cycle basis of an undirected graph
//! - `directed_cycle_basis`: Find a fundamental cycle basis of a directed graph
//! - `has_cycle`: Check if a graph contains any cycle
//! - `feedback_edge_set`: Find a minimum-weight set of edges whose removal breaks every cycle

use crate::graph::Graph;
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

/// Find all simple cycles in the graph.
///
/// For directed graphs, uses Johnson's algorithm.
/// For undirected graphs, uses a backtracking DFS approach that finds all
/// elementary cycles by starting from each node and exploring all paths
/// that return to the starting node.
///
/// # Arguments
/// * `graph` - The graph to search for cycles
/// * `length_bound` - Optional maximum cycle length (None for no limit)
///
/// # Returns
/// A vector of cycles, where each cycle is a vector of node IDs.
/// Each cycle is represented starting from its lexicographically smallest node
/// to avoid duplicates.
#[pyfunction]
#[pyo3(signature = (graph, length_bound=None))]
pub fn simple_cycles(graph: &Graph, length_bound: Option<usize>) -> PyResult<Vec<Vec<u64>>> {
    if graph.is_directed() {
        // For directed graphs, use Johnson's algorithm (existing implementation)
        simple_cycles_directed(graph, length_bound)
    } else {
        // For undirected graphs, use backtracking DFS
        simple_cycles_undirected(graph, length_bound)
    }
}

/// Find simple cycles in a directed graph using Johnson's algorithm: the cycles whose first node
/// (in the graph's node order) is s are those through s in the strongly connected component of
/// s among s and the nodes after it.
///
/// Those components come from splitting rather than from a search for each node (as in
/// NetworkX): a component of the whole graph, less its first node, splits into the components
/// its next first nodes need. A component of more than one node has a cycle through every node,
/// so each split is paid for by a cycle found, and a graph with few cycles takes linear time.
fn simple_cycles_directed(graph: &Graph, length_bound: Option<usize>) -> PyResult<Vec<Vec<u64>>> {
    let node_ids: Vec<u64> = graph.get_node_ids();
    let n = node_ids.len();

    if n == 0 {
        return Ok(Vec::new());
    }

    // Build adjacency list for efficient traversal
    let mut adj_list: FxHashMap<u64, Vec<u64>> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for &node_id in &node_ids {
        if let Ok(neighbors) = graph.neighbors(node_id) {
            adj_list.insert(node_id, neighbors);
        } else {
            adj_list.insert(node_id, Vec::new());
        }
    }
    let index: FxHashMap<u64, usize> = node_ids.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let adj: Vec<Vec<usize>> = node_ids
        .iter()
        .map(|v| adj_list[v].iter().map(|w| index[w]).collect())
        .collect();

    // The cycles found from each start node, put in the order of the nodes at the end
    let mut by_start: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
    let mut tarjan = Tarjan::new(n);
    let everything: Vec<usize> = (0..n).collect();
    let mut todo = tarjan.components(&adj, &everything);
    while let Some(mut part) = todo.pop() {
        let start = *part.iter().min().unwrap();
        if part.len() == 1 && !adj[start].contains(&start) {
            continue;
        }
        let start_node = node_ids[start];
        let scc: FxHashSet<u64> = part.iter().map(|&u| node_ids[u]).collect();
        let mut cycles = Vec::new();
        if let Some(bound) = length_bound {
            // Johnson's blocking is unsound under a length bound: a node blocked
            // after a search cut short by the bound may still close a cycle when
            // reached by a shorter path. Search without blocking instead, pruning
            // by each node's distance back to the start.
            let dist = distances_to_node(start_node, &adj_list, &scc);
            bounded_cycles_from_node(start_node, &adj_list, &scc, &dist, bound, &mut cycles);
        } else {
            johnson_circuits(start_node, &adj_list, &scc, &mut cycles);
        }
        by_start.push((start, cycles));
        if part.len() > 1 {
            part.retain(|&u| u != start);
            todo.extend(tarjan.components(&adj, &part));
        }
    }
    by_start.sort_unstable_by_key(|&(start, _)| start);
    Ok(by_start
        .into_iter()
        .flat_map(|(_, cycles)| cycles)
        .collect())
}

/// Tarjan's strongly connected components, of the subgraphs induced by node sets of one
/// graph, with the work arrays kept from one set to the next so that a set costs only its own
/// size. The search keeps its path on the heap, so a path of millions of nodes can't overflow
/// the stack.
struct Tarjan {
    /// Each node's place in the search order, `usize::MAX` if it hasn't been reached
    order: Vec<usize>,
    low: Vec<usize>,
    on_stack: Vec<bool>,
    inside: Vec<bool>,
}

impl Tarjan {
    fn new(n: usize) -> Self {
        Tarjan {
            order: vec![usize::MAX; n],
            low: vec![0; n],
            on_stack: vec![false; n],
            inside: vec![false; n],
        }
    }

    /// The strongly connected components of the subgraph of `adj` induced by `nodes`
    fn components(&mut self, adj: &[Vec<usize>], nodes: &[usize]) -> Vec<Vec<usize>> {
        for &u in nodes {
            self.inside[u] = true;
        }
        let mut out = Vec::new();
        let mut count = 0;
        let mut stack: Vec<usize> = Vec::new();
        // The search path: each node with the place of the next neighbor to try
        let mut path: Vec<(usize, usize)> = Vec::new();
        for &root in nodes {
            if self.order[root] != usize::MAX {
                continue;
            }
            self.order[root] = count;
            self.low[root] = count;
            count += 1;
            stack.push(root);
            self.on_stack[root] = true;
            path.push((root, 0));
            while let Some(&(u, next)) = path.last() {
                if let Some(&w) = adj[u].get(next) {
                    path.last_mut().unwrap().1 += 1;
                    if !self.inside[w] {
                        continue;
                    }
                    if self.order[w] == usize::MAX {
                        self.order[w] = count;
                        self.low[w] = count;
                        count += 1;
                        stack.push(w);
                        self.on_stack[w] = true;
                        path.push((w, 0));
                    } else if self.on_stack[w] {
                        self.low[u] = self.low[u].min(self.order[w]);
                    }
                    continue;
                }
                path.pop();
                if let Some(&(parent, _)) = path.last() {
                    self.low[parent] = self.low[parent].min(self.low[u]);
                }
                if self.low[u] == self.order[u] {
                    let mut component = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        self.on_stack[w] = false;
                        component.push(w);
                        if w == u {
                            break;
                        }
                    }
                    out.push(component);
                }
            }
        }
        for &u in nodes {
            self.inside[u] = false;
            self.order[u] = usize::MAX;
        }
        out
    }
}

/// Number of edges on a shortest path from each node of `scc` to `target`, within `scc`.
fn distances_to_node(
    target: u64,
    adj_list: &FxHashMap<u64, Vec<u64>>,
    scc: &FxHashSet<u64>,
) -> FxHashMap<u64, usize> {
    let mut preds: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
    for &u in scc {
        for &v in adj_list.get(&u).map(Vec::as_slice).unwrap_or(&[]) {
            if scc.contains(&v) {
                preds.entry(v).or_default().push(u);
            }
        }
    }
    let mut dist: FxHashMap<u64, usize> = FxHashMap::default();
    dist.insert(target, 0);
    let mut queue = VecDeque::from([target]);
    while let Some(v) = queue.pop_front() {
        let d = dist[&v];
        for &u in preds.get(&v).map(Vec::as_slice).unwrap_or(&[]) {
            if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(u) {
                e.insert(d + 1);
                queue.push_back(u);
            }
        }
    }
    dist
}

/// Backtracking search for the cycles through `start` with at most `bound` nodes.
///
/// No node is ever blocked, so no cycle is missed; a neighbor is entered only if the
/// shortest way back from it to `start` still fits within the bound. The path and, for each node
/// on it, the neighbors not yet tried live on the heap, so a long path can't overflow the stack.
fn bounded_cycles_from_node(
    start: u64,
    adj_list: &FxHashMap<u64, Vec<u64>>,
    scc: &FxHashSet<u64>,
    dist: &FxHashMap<u64, usize>,
    bound: usize,
    cycles: &mut Vec<Vec<u64>>,
) {
    let neighbors = |node: u64| adj_list.get(&node).map_or(&[][..], Vec::as_slice);
    let mut path = vec![start];
    let mut path_set = FxHashSet::from_iter([start]);
    let mut pending = vec![neighbors(start)];
    while let Some(rest) = pending.last_mut() {
        let Some((&neighbor, tail)) = rest.split_first() else {
            pending.pop();
            path_set.remove(&path.pop().unwrap());
            continue;
        };
        *rest = tail;
        if !scc.contains(&neighbor) {
            continue;
        }
        if neighbor == start {
            if path.len() <= bound {
                cycles.push(path.clone());
            }
        } else if !path_set.contains(&neighbor)
            && dist
                .get(&neighbor)
                .is_some_and(|&d| path.len() + d <= bound)
        {
            path.push(neighbor);
            path_set.insert(neighbor);
            pending.push(neighbors(neighbor));
        }
    }
}

/// Find simple cycles in an undirected graph using backtracking DFS
fn simple_cycles_undirected(graph: &Graph, length_bound: Option<usize>) -> PyResult<Vec<Vec<u64>>> {
    let node_ids: Vec<u64> = graph.get_node_ids();
    let n = node_ids.len();

    if n == 0 {
        return Ok(Vec::new());
    }

    // Build adjacency list
    let mut adj_list: FxHashMap<u64, Vec<u64>> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for &node_id in &node_ids {
        if let Ok(neighbors) = graph.neighbors(node_id) {
            adj_list.insert(node_id, neighbors);
        } else {
            adj_list.insert(node_id, Vec::new());
        }
    }

    // Create node index mapping for canonical ordering
    let node_to_idx: FxHashMap<u64, usize> = node_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();

    let mut all_cycles: Vec<Vec<u64>> = Vec::new();
    let mut seen_cycles: FxHashSet<Vec<u64>> = FxHashSet::default();

    // Try starting from each node
    for &start_node in &node_ids {
        find_cycles_undirected_dfs(
            start_node,
            &adj_list,
            &node_to_idx,
            &mut all_cycles,
            &mut seen_cycles,
            length_bound,
        );
    }

    Ok(all_cycles)
}

/// DFS helper for finding the cycles through `start` in undirected graphs.
///
/// The path and, for each node on it, the node before it and the neighbors not yet tried live on
/// the heap, so a long path can't overflow the stack.
fn find_cycles_undirected_dfs(
    start: u64,
    adj_list: &FxHashMap<u64, Vec<u64>>,
    node_to_idx: &FxHashMap<u64, usize>,
    cycles: &mut Vec<Vec<u64>>,
    seen_cycles: &mut FxHashSet<Vec<u64>>,
    length_bound: Option<usize>,
) {
    let neighbors = |node: u64| adj_list.get(&node).map_or(&[][..], Vec::as_slice);
    let start_idx = node_to_idx.get(&start).copied().unwrap_or(0);
    let mut path = vec![start];
    let mut path_set = FxHashSet::from_iter([start]);
    let mut pending: Vec<(Option<u64>, &[u64])> = vec![(None, neighbors(start))];
    while let Some((prev, rest)) = pending.last_mut() {
        let prev = *prev;
        let Some((&neighbor, tail)) = rest.split_first() else {
            pending.pop();
            path_set.remove(&path.pop().unwrap());
            continue;
        };
        *rest = tail;
        // Skip the edge we came from (avoid trivial backtracking)
        if Some(neighbor) == prev {
            continue;
        }

        if neighbor == start && path.len() >= 3 {
            // Found a cycle - canonicalize it
            let canonical = canonicalize_cycle(&path, node_to_idx);
            if !seen_cycles.contains(&canonical) {
                // Check length bound
                if length_bound.is_none_or(|bound| path.len() <= bound) {
                    seen_cycles.insert(canonical);
                    cycles.push(path.clone());
                }
            }
        } else if !path_set.contains(&neighbor)
            // Only continue if neighbor index >= start index to avoid finding same cycle twice
            && node_to_idx.get(&neighbor).copied().unwrap_or(0) >= start_idx
            // Check if adding this node would exceed length bound
            && length_bound.is_none_or(|bound| path.len() < bound)
        {
            let current = *path.last().unwrap();
            path.push(neighbor);
            path_set.insert(neighbor);
            pending.push((Some(current), neighbors(neighbor)));
        }
    }
}

/// Canonicalize a cycle for deduplication
/// Returns the lexicographically smallest rotation of the cycle
fn canonicalize_cycle(cycle: &[u64], node_to_idx: &FxHashMap<u64, usize>) -> Vec<u64> {
    if cycle.is_empty() {
        return Vec::new();
    }

    let n = cycle.len();

    // Find the position of the minimum element (by index)
    let min_pos = (0..n)
        .min_by_key(|&i| node_to_idx.get(&cycle[i]).copied().unwrap_or(usize::MAX))
        .unwrap_or(0);

    // Determine direction: compare neighbors of min element
    let next_pos = (min_pos + 1) % n;
    let prev_pos = (min_pos + n - 1) % n;

    let next_idx = node_to_idx
        .get(&cycle[next_pos])
        .copied()
        .unwrap_or(usize::MAX);
    let prev_idx = node_to_idx
        .get(&cycle[prev_pos])
        .copied()
        .unwrap_or(usize::MAX);

    let mut result = Vec::with_capacity(n);

    if next_idx <= prev_idx {
        // Forward direction
        for i in 0..n {
            result.push(cycle[(min_pos + i) % n]);
        }
    } else {
        // Reverse direction
        for i in 0..n {
            result.push(cycle[(min_pos + n - i) % n]);
        }
    }

    result
}

// ============================================================================
// Cycle Basis Algorithms
// ============================================================================

/// Path cost for `minimum_cycle_basis`: total weight, then number of edges.
///
/// Comparing the edge count after the weight makes every edge cost more than
/// none, so zero-weight edges still give simple shortest paths.
#[derive(Clone, Copy)]
struct BasisCost {
    weight: f64,
    hops: u32,
}

impl BasisCost {
    const ZERO: BasisCost = BasisCost {
        weight: 0.0,
        hops: 0,
    };

    fn plus(self, weight: f64) -> BasisCost {
        BasisCost {
            weight: self.weight + weight,
            hops: self.hops + 1,
        }
    }

    fn join(self, other: BasisCost) -> BasisCost {
        BasisCost {
            weight: self.weight + other.weight,
            hops: self.hops + other.hops,
        }
    }

    fn order(&self, other: &BasisCost) -> Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then(self.hops.cmp(&other.hops))
    }
}

/// Min-heap entry for the shortest-path trees in `minimum_cycle_basis`
struct BasisHeapEntry {
    cost: BasisCost,
    node: u32,
}

impl PartialEq for BasisHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for BasisHeapEntry {}

impl Ord for BasisHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for a min-heap; ties go to the smaller node index
        other
            .cost
            .order(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for BasisHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Get edge weight from graph, using the weight field or the attribute named by `weight=`,
/// which every edge must hold as a number (`"weight"` falls back to the weight field)
fn get_edge_weight(graph: &Graph, edge_id: u64, weight_attr: Option<&str>) -> PyResult<f64> {
    let Some(edge) = graph.get_edge(edge_id) else {
        return Ok(1.0);
    };
    match weight_attr {
        Some(attr_name) => Python::with_gil(|py| {
            crate::utils::require_named_edge_weight(py, &edge, attr_name, "weight_attr")
        }),
        None => Ok(edge.weight.unwrap_or(1.0)),
    }
}

/// Returns a list of fundamental cycles forming a cycle basis of the graph.
///
/// A cycle basis is a minimal set of cycles such that any cycle in the graph
/// can be expressed as a symmetric difference (XOR) of cycles in the basis.
/// For a connected graph with V vertices and E edges, the cycle basis has
/// exactly E - V + 1 cycles (the cyclomatic complexity).
///
/// The algorithm works by:
/// 1. Building a spanning tree using BFS from a root node
/// 2. For each non-tree edge (called a "back edge"), finding the fundamental
///    cycle it creates with the tree path
///
/// # Arguments
/// * `graph` - The undirected graph to find cycle basis for
/// * `root` - Optional root node ID to start BFS from. If None, uses the first node.
///
/// # Returns
/// A vector of cycles, where each cycle is a vector of node IDs representing
/// the cycle path. Each node appears once except the implicit return to start.
///
/// # Errors
/// Returns an error if the graph is directed (cycle basis only applies to undirected graphs).
#[pyfunction]
#[pyo3(signature = (graph, root=None))]
pub fn cycle_basis(graph: &Graph, root: Option<u64>) -> PyResult<Vec<Vec<u64>>> {
    if graph.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "cycle_basis() is only defined for undirected graphs",
        ));
    }

    let node_ids: Vec<u64> = graph.get_node_ids();
    let n = node_ids.len();

    if n == 0 {
        return Ok(Vec::new());
    }

    // Build adjacency list for efficient traversal
    let mut adj_list: FxHashMap<u64, Vec<u64>> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for &node_id in &node_ids {
        if let Ok(neighbors) = graph.neighbors(node_id) {
            adj_list.insert(node_id, neighbors);
        } else {
            adj_list.insert(node_id, Vec::new());
        }
    }

    // Track which nodes have been processed (across all components)
    let mut global_seen: FxHashSet<u64> =
        FxHashSet::with_capacity_and_hasher(n, Default::default());
    let mut cycles = Vec::new();

    // Start with the specified root (or first node)
    let start_nodes: Vec<u64> = if let Some(r) = root {
        // Verify root exists
        if !adj_list.contains_key(&r) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Root node {} not found in graph",
                r
            )));
        }
        let mut starts = vec![r];
        // Add remaining nodes for disconnected components
        for &node in &node_ids {
            if node != r {
                starts.push(node);
            }
        }
        starts
    } else {
        node_ids.clone()
    };

    // Process each connected component
    for &start_node in &start_nodes {
        if global_seen.contains(&start_node) {
            continue;
        }

        // BFS to build spanning tree and find back edges
        let mut parent: FxHashMap<u64, u64> = FxHashMap::default();
        let mut visited: FxHashSet<u64> = FxHashSet::default();
        let mut queue = VecDeque::new();

        queue.push_back(start_node);
        visited.insert(start_node);
        global_seen.insert(start_node);

        // Track edges we've seen in BFS (to avoid counting same edge twice in undirected graph)
        let mut tree_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
        let mut back_edges: Vec<(u64, u64)> = Vec::new();

        while let Some(current) = queue.pop_front() {
            if let Some(neighbors) = adj_list.get(&current) {
                for &neighbor in neighbors {
                    // Normalize edge for undirected comparison
                    let edge = if current < neighbor {
                        (current, neighbor)
                    } else {
                        (neighbor, current)
                    };

                    if !visited.contains(&neighbor) {
                        // Tree edge
                        visited.insert(neighbor);
                        global_seen.insert(neighbor);
                        parent.insert(neighbor, current);
                        tree_edges.insert(edge);
                        queue.push_back(neighbor);
                    } else if !tree_edges.contains(&edge) {
                        // Back edge - creates a fundamental cycle
                        // Only add if we haven't seen this edge as a tree edge or back edge
                        let back_edge = (current, neighbor);
                        // Check if reverse already added
                        let reverse = (neighbor, current);
                        if !back_edges.contains(&reverse) {
                            back_edges.push(back_edge);
                        }
                    }
                }
            }
        }

        // For each back edge, find the fundamental cycle
        for (u, v) in back_edges {
            // Find path from u to v through the spanning tree
            // Get ancestors of u and v
            let mut ancestors_u: Vec<u64> = Vec::new();
            let mut node = u;
            ancestors_u.push(node);
            while let Some(&p) = parent.get(&node) {
                ancestors_u.push(p);
                node = p;
            }

            let mut ancestors_v: Vec<u64> = Vec::new();
            node = v;
            ancestors_v.push(node);
            while let Some(&p) = parent.get(&node) {
                ancestors_v.push(p);
                node = p;
            }

            // Find lowest common ancestor (LCA)
            let ancestors_u_set: FxHashSet<u64> = ancestors_u.iter().copied().collect();

            let mut lca = None;
            for &ancestor in &ancestors_v {
                if ancestors_u_set.contains(&ancestor) {
                    lca = Some(ancestor);
                    break;
                }
            }

            // Build cycle: path from u to LCA + path from LCA to v (reversed)
            if let Some(lca_node) = lca {
                let mut cycle = Vec::new();

                // Path from u to LCA
                for &ancestor in &ancestors_u {
                    cycle.push(ancestor);
                    if ancestor == lca_node {
                        break;
                    }
                }

                // Path from LCA to v (skip LCA since it's already included)
                let mut v_to_lca: Vec<u64> = Vec::new();
                for &ancestor in &ancestors_v {
                    if ancestor == lca_node {
                        break;
                    }
                    v_to_lca.push(ancestor);
                }
                v_to_lca.reverse();
                cycle.extend(v_to_lca);

                if cycle.len() >= 3 {
                    cycles.push(cycle);
                }
            }
        }
    }

    Ok(cycles)
}

/// Returns a minimum weight cycle basis for an undirected graph.
///
/// A minimum cycle basis is a cycle basis where the sum of weights of all
/// cycles is minimized. For unweighted graphs, this minimizes the sum of
/// cycle lengths.
///
/// This implements Horton's algorithm, with each cycle generated only from its
/// smallest vertex:
/// 1. For each vertex r, grow a shortest-path tree over the vertices not smaller
///    than r. Every edge (a, b) outside the tree whose tree paths from r meet
///    only at r closes a candidate cycle r..a, b..r.
/// 2. Sort the candidates by weight and keep each one that is linearly
///    independent (over GF(2)) of those already kept, until the basis has
///    E - V + C cycles.
///
/// Cycles are compared by total weight and then by number of edges, so
/// zero-weight edges are allowed. Self-loops give one-node cycles and
/// parallel edges give two-node cycles.
///
/// # Arguments
/// * `graph` - The undirected graph to find minimum cycle basis for
/// * `weight` - Optional edge attribute name to use as weight. If None, uses
///              the default edge weight (or 1.0 if not set).
///
/// # Returns
/// A vector of cycles forming a minimum weight cycle basis. Each cycle starts
/// at its smallest node ID.
///
/// # Errors
/// Returns an error if the graph is directed or an edge weight is negative or NaN.
#[pyfunction]
#[pyo3(signature = (graph, weight=None))]
pub fn minimum_cycle_basis(graph: &Graph, weight: Option<String>) -> PyResult<Vec<Vec<u64>>> {
    if graph.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "minimum_cycle_basis() is only defined for undirected graphs",
        ));
    }

    const NONE: u32 = u32::MAX;

    let mut node_ids: Vec<u64> = graph.get_node_ids();
    node_ids.sort_unstable();
    let n = node_ids.len();
    let index: FxHashMap<u64, u32> = node_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i as u32))
        .collect();

    let weight_attr = weight.as_deref();
    let mut edges = graph.edges();
    edges.sort_unstable_by_key(|&(edge_id, _, _)| edge_id);
    let m = edges.len();

    // Edge endpoints and weights, indexed by position in `edges`
    let mut ends: Vec<(u32, u32)> = Vec::with_capacity(m);
    let mut weights: Vec<f64> = Vec::with_capacity(m);
    for &(edge_id, source, target) in &edges {
        let w = get_edge_weight(graph, edge_id, weight_attr)?;
        if w.is_nan() || w < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "minimum_cycle_basis() requires non-negative edge weights, \
                 but edge {} has weight {}",
                edge_id, w
            )));
        }
        ends.push((index[&source], index[&target]));
        // Adding 0.0 turns -0.0 into 0.0, so total_cmp treats them alike
        weights.push(w + 0.0);
    }

    // Adjacency as (neighbor, edge) pairs, without self-loops
    let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    for (e, &(a, b)) in ends.iter().enumerate() {
        if a != b {
            adj[a as usize].push((b, e as u32));
            adj[b as usize].push((a, e as u32));
        }
    }

    // A spanning forest. Every other edge (self-loops included) is a chord, and
    // the chords a cycle uses identify it in the cycle space, which has one
    // dimension per chord (E - V + C).
    let mut in_forest = vec![false; m];
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &(v, e) in &adj[u] {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    in_forest[e as usize] = true;
                    queue.push_back(v as usize);
                }
            }
        }
    }
    let mut chord = vec![NONE; m];
    let mut num_chords = 0usize;
    for e in 0..m {
        if !in_forest[e] {
            chord[e] = num_chords as u32;
            num_chords += 1;
        }
    }
    if num_chords == 0 {
        return Ok(Vec::new());
    }

    // Candidate cycles as (cost, root, closing edge). A cycle is generated only
    // from its smallest vertex, using paths that avoid smaller vertices, so each
    // cycle appears at most once.
    let mut candidates: Vec<(BasisCost, u32, u32)> = Vec::new();
    for (e, &(a, b)) in ends.iter().enumerate() {
        if a == b {
            candidates.push((BasisCost::ZERO.plus(weights[e]), a, e as u32));
        }
    }

    // Shortest-path tree of each root r: the tree edge into each vertex r..n
    let mut trees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut dist = vec![BasisCost::ZERO; n];
    let mut pred = vec![NONE; n];
    let mut branch = vec![NONE; n];
    let mut reached = vec![false; n];
    let mut settled = vec![false; n];
    let mut touched: Vec<u32> = Vec::new();
    let mut heap = BinaryHeap::new();
    let other_end = |e: u32, v: u32| {
        let (a, b) = ends[e as usize];
        if a == v {
            b
        } else {
            a
        }
    };

    for r in 0..n as u32 {
        for &v in &touched {
            reached[v as usize] = false;
            settled[v as usize] = false;
            pred[v as usize] = NONE;
        }
        touched.clear();
        if adj[r as usize].is_empty() {
            continue;
        }

        reached[r as usize] = true;
        dist[r as usize] = BasisCost::ZERO;
        touched.push(r);
        heap.push(BasisHeapEntry {
            cost: BasisCost::ZERO,
            node: r,
        });
        while let Some(BasisHeapEntry { cost, node: u }) = heap.pop() {
            let ui = u as usize;
            if settled[ui] {
                continue;
            }
            settled[ui] = true;
            // The child of r that the tree path to u goes through
            branch[ui] = if u == r {
                r
            } else {
                let parent = other_end(pred[ui], u);
                if parent == r {
                    u
                } else {
                    branch[parent as usize]
                }
            };
            for &(v, e) in &adj[ui] {
                let vi = v as usize;
                if v < r || settled[vi] {
                    continue;
                }
                let c = cost.plus(weights[e as usize]);
                if !reached[vi] || c.order(&dist[vi]) == Ordering::Less {
                    if !reached[vi] {
                        reached[vi] = true;
                        touched.push(v);
                    }
                    dist[vi] = c;
                    pred[vi] = e;
                    heap.push(BasisHeapEntry { cost: c, node: v });
                }
            }
        }

        let before = candidates.len();
        for &a in &touched {
            for &(b, e) in &adj[a as usize] {
                // Visit each edge once, from its source end
                if ends[e as usize].0 != a || !reached[b as usize] {
                    continue;
                }
                let (ai, bi) = (a as usize, b as usize);
                if pred[ai] == e || pred[bi] == e || branch[ai] == branch[bi] {
                    continue;
                }
                let cost = dist[ai].join(dist[bi]).plus(weights[e as usize]);
                candidates.push((cost, r, e));
            }
        }
        if candidates.len() > before {
            trees[r as usize] = pred[r as usize..].to_vec();
        }
    }

    candidates.sort_unstable_by(|x, y| x.0.order(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));

    // Greedy selection, with Gaussian elimination over GF(2) on chord vectors.
    // `pivots[p]` holds the kept vector whose lowest set bit is p.
    let words = num_chords.div_ceil(64);
    let mut pivots: Vec<Option<Vec<u64>>> = vec![None; num_chords];
    let mut basis: Vec<Vec<u64>> = Vec::with_capacity(num_chords);

    for &(_, r, e) in &candidates {
        let (a, b) = ends[e as usize];
        let mut bits = vec![0u64; words];
        let mut toggle = |edge: u32| {
            let c = chord[edge as usize];
            if c != NONE {
                bits[c as usize / 64] ^= 1u64 << (c % 64);
            }
        };
        toggle(e);
        let tree = &trees[r as usize];
        // Tree path from `end` back to r, excluding r
        let path_to_root = |end: u32| {
            let mut path = Vec::new();
            let mut v = end;
            while v != r {
                path.push(v);
                v = other_end(tree[(v - r) as usize], v);
            }
            path
        };
        let (path_a, path_b) = if a == b {
            (Vec::new(), Vec::new())
        } else {
            (path_to_root(a), path_to_root(b))
        };
        for &v in path_a.iter().chain(&path_b) {
            toggle(tree[(v - r) as usize]);
        }

        if !insert_independent(&mut bits, &mut pivots) {
            continue;
        }

        // r, the path down to b, then the path back up from a
        let cycle: Vec<u64> = if a == b {
            vec![node_ids[a as usize]]
        } else {
            std::iter::once(r)
                .chain(path_b.into_iter().rev())
                .chain(path_a)
                .map(|v| node_ids[v as usize])
                .collect()
        };
        basis.push(cycle);
        if basis.len() == num_chords {
            break;
        }
    }

    Ok(basis)
}

/// Reduce `bits` against the kept vectors and keep it if anything is left.
/// Returns whether `bits` was independent of them.
fn insert_independent(bits: &mut Vec<u64>, pivots: &mut [Option<Vec<u64>>]) -> bool {
    let mut w = 0;
    while w < bits.len() {
        if bits[w] == 0 {
            w += 1;
            continue;
        }
        let p = w * 64 + bits[w].trailing_zeros() as usize;
        match pivots[p].as_ref() {
            // The row's lowest bit is p, so only bits from word w up change
            Some(row) => {
                for i in w..bits.len() {
                    bits[i] ^= row[i];
                }
            }
            None => {
                pivots[p] = Some(std::mem::take(bits));
                return true;
            }
        }
    }
    false
}

/// Johnson's circuit search: the cycles through `start` within `scc`.
///
/// Every cycle is found (blocking only skips nodes that can't currently lead back to `start`).
/// The path and, for each node on it, the neighbors not yet tried and whether a cycle was found
/// through it live on the heap, so a cycle of millions of nodes can't overflow the stack.
fn johnson_circuits(
    start: u64,
    adj_list: &FxHashMap<u64, Vec<u64>>,
    scc: &FxHashSet<u64>,
    cycles: &mut Vec<Vec<u64>>,
) {
    let neighbors = |node: u64| adj_list.get(&node).map_or(&[][..], Vec::as_slice);
    let capacity = scc.len();
    let mut blocked: FxHashSet<u64> =
        FxHashSet::with_capacity_and_hasher(capacity, Default::default());
    let mut blocked_map: FxHashMap<u64, FxHashSet<u64>> =
        FxHashMap::with_capacity_and_hasher(capacity, Default::default());
    let mut path = Vec::with_capacity(capacity);
    let mut path_set = FxHashSet::with_capacity_and_hasher(capacity, Default::default());
    blocked.insert(start);
    path.push(start);
    path_set.insert(start);
    let mut pending: Vec<(&[u64], bool)> = vec![(neighbors(start), false)];

    while let Some((rest, found_cycle)) = pending.last_mut() {
        if let Some((&neighbor, tail)) = rest.split_first() {
            *rest = tail;
            if !scc.contains(&neighbor) {
                continue;
            }
            if neighbor == start {
                *found_cycle = true;
                cycles.push(path.clone());
            } else if !blocked.contains(&neighbor) && !path_set.contains(&neighbor) {
                // Continue DFS
                blocked.insert(neighbor);
                path.push(neighbor);
                path_set.insert(neighbor);
                pending.push((neighbors(neighbor), false));
            }
            continue;
        }

        // All neighbors tried: backtrack
        let found_cycle = *found_cycle;
        pending.pop();
        let current = path.pop().unwrap();
        path_set.remove(&current);
        if found_cycle {
            unblock(current, &mut blocked, &mut blocked_map);
        } else {
            // Add current to blocked map of its neighbors
            for &neighbor in neighbors(current) {
                if scc.contains(&neighbor) {
                    blocked_map.entry(neighbor).or_default().insert(current);
                }
            }
        }
        if let Some((_, parent_found)) = pending.last_mut() {
            *parent_found |= found_cycle;
        }
    }
}

/// Unblock a node and, in turn, every blocked node that depends on it
#[inline]
fn unblock(
    node: u64,
    blocked: &mut FxHashSet<u64>,
    blocked_map: &mut FxHashMap<u64, FxHashSet<u64>>,
) {
    blocked.remove(&node);
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        for blocked_node in blocked_map.remove(&node).unwrap_or_default() {
            if blocked.remove(&blocked_node) {
                stack.push(blocked_node);
            }
        }
    }
}

/// Detect if graph has any cycle
pub fn has_cycle(graph: &Graph) -> bool {
    if graph.is_directed() {
        has_directed_cycle(graph)
    } else {
        has_undirected_cycle(graph)
    }
}

/// Directed cycle check by Kahn's algorithm.
///
/// Nodes with no incoming arcs are removed one at a time, which may free others; a node that is
/// never removed is on a cycle or reachable from one. Unlike a DFS, this doesn't recurse, so a
/// path of millions of nodes can't overflow the stack.
pub(crate) fn has_directed_cycle(graph: &Graph) -> bool {
    let adj = graph.get_adjacency_list();
    let mut indegree: FxHashMap<u64, usize> =
        graph.get_node_ids().into_iter().map(|v| (v, 0)).collect();
    for targets in adj.values() {
        for target in targets {
            *indegree.entry(*target).or_insert(0) += 1;
        }
    }
    let mut ready: Vec<u64> = indegree
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&v, _)| v)
        .collect();
    let mut removed = 0;
    while let Some(v) = ready.pop() {
        removed += 1;
        for target in adj.get(&v).map_or(&[][..], Vec::as_slice) {
            let d = indegree.get_mut(target).unwrap();
            *d -= 1;
            if *d == 0 {
                ready.push(*target);
            }
        }
    }
    removed < indegree.len()
}

/// Undirected cycle check via union-find over the edge list.
///
/// A DFS over the (symmetric) adjacency list would see the edge back to the
/// parent as a cycle, so every graph with an edge would report one. Here an
/// edge closes a cycle only if it is a self-loop or its endpoints are already
/// connected, which also counts parallel edges, as a multigraph should.
fn has_undirected_cycle(graph: &Graph) -> bool {
    let mut parent: FxHashMap<u64, u64> = FxHashMap::default();

    fn find(parent: &mut FxHashMap<u64, u64>, x: u64) -> u64 {
        let mut root = x;
        while let Some(&p) = parent.get(&root) {
            if p == root {
                break;
            }
            root = p;
        }
        // path compression
        let mut cur = x;
        while cur != root {
            let next = *parent.get(&cur).unwrap_or(&root);
            parent.insert(cur, root);
            cur = next;
        }
        root
    }

    for (_, u, v) in graph.edges() {
        if u == v {
            return true;
        }
        parent.entry(u).or_insert(u);
        parent.entry(v).or_insert(v);
        let (ru, rv) = (find(&mut parent, u), find(&mut parent, v));
        if ru == rv {
            return true;
        }
        parent.insert(ru, rv);
    }
    false
}

/// Find a fundamental cycle basis for a directed graph.
///
/// Every cycle follows the arcs, and there are m - n + p of them: the arcs with
/// both ends in one strongly connected component, less the nodes, plus the
/// components. Each self-loop is a cycle of its own.
///
/// In each strongly connected component of two or more nodes, a breadth-first
/// out-tree and in-tree are grown from the component's lowest node r. Each arc
/// u -> v outside the out-tree closes one cycle, with the walk v ~> r ~> u along
/// the in-tree and then the out-tree, any stretch that comes back to a node cut
/// out. That is one cycle per arc outside the out-tree, the component's
/// cycle-space dimension m_c - n_c + 1, and they are independent: an arc in
/// neither tree is in no cycle but its own, and the cycle of an in-tree arc x -> y
/// uses only in-tree arcs nearer r than x, so taken nearest r first, each brings
/// in an arc the earlier ones lack.
///
/// The time is O(V + E) plus the total length of the cycles returned.
///
/// Returns cycles as lists of node IDs, [v0, v1, ..., vk] standing for
/// v0 -> v1 -> ... -> vk -> v0, each starting from its lowest node ID.
#[pyfunction]
pub fn directed_cycle_basis(graph: &Graph) -> PyResult<Vec<Vec<u64>>> {
    if !graph.is_directed() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "directed_cycle_basis() is only defined for directed graphs. Use cycle_basis() for undirected graphs."
        ));
    }

    let sccs = crate::algorithms::connectivity::strongly_connected_components(graph)
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    // The components of two or more nodes, each sorted so that its lowest node is
    // index 0, and every node's (component, index)
    let mut members: Vec<Vec<u64>> = Vec::new();
    let mut place: FxHashMap<u64, (usize, usize)> = FxHashMap::default();
    for scc in sccs.iter().filter(|scc| scc.len() > 1) {
        let mut nodes = scc.clone();
        nodes.sort_unstable();
        for (i, &node) in nodes.iter().enumerate() {
            place.insert(node, (members.len(), i));
        }
        members.push(nodes);
    }

    // Self-loops are one-node cycles, each its own basis element; the other arcs
    // go to the component holding both ends, if there is one
    let mut cycles: Vec<Vec<u64>> = Vec::new();
    let mut arcs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); members.len()];
    for (_, u, v) in graph.edges() {
        if u == v {
            cycles.push(vec![u]);
        } else if let (Some(&(cu, iu)), Some(&(cv, iv))) = (place.get(&u), place.get(&v)) {
            if cu == cv {
                arcs[cu].push((iu, iv));
            }
        }
    }
    for (nodes, arcs) in members.iter().zip(&arcs) {
        component_cycles(nodes, arcs, &mut cycles);
    }

    // Report each cycle starting at its smallest node ID (rotation keeps the
    // arc order), so the output doesn't depend on hash or search order.
    for c in cycles.iter_mut() {
        if let Some(pos) = c
            .iter()
            .enumerate()
            .min_by_key(|&(_, v)| *v)
            .map(|(i, _)| i)
        {
            c.rotate_left(pos);
        }
    }

    Ok(cycles)
}

/// The basis cycles of one strongly connected component, as `directed_cycle_basis`
/// describes: `nodes` holds its node IDs, lowest first, and `arcs` its arcs as
/// index pairs into `nodes`.
fn component_cycles(nodes: &[u64], arcs: &[(usize, usize)], cycles: &mut Vec<Vec<u64>>) {
    let n = nodes.len();
    let mut succ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut pred: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (a, &(u, v)) in arcs.iter().enumerate() {
        succ[u].push((v, a));
        pred[v].push((u, a));
    }
    // parent[x]: the node before x in the out-tree, and the arc between them;
    // next[x]: the node after x in the in-tree, on the way to node 0
    let parent = bfs_tree(&succ);
    let next = bfs_tree(&pred);
    let mut in_out_tree = vec![false; arcs.len()];
    for &(_, a) in &parent[1..] {
        in_out_tree[a] = true;
    }

    let mut walk: Vec<usize> = Vec::new();
    let mut down: Vec<usize> = Vec::new();
    let mut path: Vec<usize> = Vec::new();
    let mut position = vec![usize::MAX; n]; // where a node is in `path`
    for (a, &(u, v)) in arcs.iter().enumerate() {
        if in_out_tree[a] {
            continue;
        }
        // From v up the in-tree to node 0, then down the out-tree to u
        walk.clear();
        let mut x = v;
        walk.push(x);
        while x != 0 {
            x = next[x].0;
            walk.push(x);
        }
        down.clear();
        let mut x = u;
        while x != 0 {
            down.push(x);
            x = parent[x].0;
        }
        walk.extend(down.iter().rev());

        // Cut out every stretch that comes back to a node, leaving a path
        path.clear();
        for &x in &walk {
            if position[x] == usize::MAX {
                position[x] = path.len();
                path.push(x);
            } else {
                for &y in &path[position[x] + 1..] {
                    position[y] = usize::MAX;
                }
                path.truncate(position[x] + 1);
            }
        }
        for &y in &path {
            position[y] = usize::MAX;
        }
        // The path runs v ~> u, and the arc u -> v closes it
        cycles.push(path.iter().map(|&i| nodes[i]).collect());
    }
}

/// A breadth-first tree from node 0 over `adj` (lists of (neighbor, arc)): for
/// each node, the node it was reached from and the arc used (unset for node 0).
fn bfs_tree(adj: &[Vec<(usize, usize)>]) -> Vec<(usize, usize)> {
    let mut link = vec![(usize::MAX, usize::MAX); adj.len()];
    let mut seen = vec![false; adj.len()];
    seen[0] = true;
    let mut queue = VecDeque::from([0]);
    while let Some(x) = queue.pop_front() {
        for &(y, a) in &adj[x] {
            if !seen[y] {
                seen[y] = true;
                link[y] = (x, a);
                queue.push_back(y);
            }
        }
    }
    link
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_directed_simple_cycles_empty_graph() {
        let graph = Graph::new_rust(true, false);
        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 0);
    }

    #[test]
    fn test_directed_simple_cycles_single_node_no_loop() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 0);
    }

    #[test]
    fn test_directed_simple_cycles_self_loop() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_edge_by_label("A", "A", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), 1);
    }

    #[test]
    fn test_directed_simple_cycles_simple_cycle() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("C", "A", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), 3);
    }

    #[test]
    fn test_directed_simple_cycles_two_node_cycle() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "A", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), 2);
    }

    #[test]
    fn test_directed_simple_cycles_multiple_cycles() {
        let mut graph = Graph::new_rust(true, false);
        // Create two separate cycles
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");
        graph.add_test_node("D");

        // First cycle: A -> B -> A
        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "A", None);

        // Second cycle: C -> D -> C
        graph.add_test_edge_by_label("C", "D", None);
        graph.add_test_edge_by_label("D", "C", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 2);
    }

    #[test]
    fn test_directed_simple_cycles_overlapping() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        // Create overlapping cycles: A->B->A and A->B->C->A
        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "A", None);
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("C", "A", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 2);
    }

    #[test]
    fn test_directed_simple_cycles_length_bound() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        // Two-node cycle
        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "A", None);

        // Three-node cycle
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("C", "A", None);

        // All cycles
        let all_cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(all_cycles.len(), 2);

        // Only cycles of at most two nodes
        let short_cycles = simple_cycles(&graph, Some(2)).unwrap();
        assert_eq!(short_cycles.len(), 1);
        assert_eq!(short_cycles[0].len(), 2);
    }

    #[test]
    fn test_directed_simple_cycles_dag() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);

        let cycles = simple_cycles(&graph, None).unwrap();
        assert_eq!(cycles.len(), 0);
    }

    #[test]
    fn test_has_cycle_acyclic_graph() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);

        assert!(!has_cycle(&graph));
    }

    #[test]
    fn test_has_cycle_cyclic_graph() {
        let mut graph = Graph::new_rust(true, false);
        graph.add_test_node("A");
        graph.add_test_node("B");
        graph.add_test_node("C");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("C", "A", None);

        assert!(has_cycle(&graph));
    }

    #[test]
    fn test_has_cycle_undirected_tree_is_acyclic() {
        let mut graph = Graph::new_rust(false, false);
        for l in ["A", "B", "C", "D"] {
            graph.add_test_node(l);
        }
        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("B", "D", None);
        assert!(!has_cycle(&graph));
    }

    #[test]
    fn test_has_cycle_undirected_triangle() {
        let mut graph = Graph::new_rust(false, false);
        for l in ["A", "B", "C"] {
            graph.add_test_node(l);
        }
        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("B", "C", None);
        graph.add_test_edge_by_label("C", "A", None);
        assert!(has_cycle(&graph));
    }

    #[test]
    fn test_directed_cycle_basis_follows_arrows() {
        // House: A->B->C->A plus C->E->D->B. Every basis cycle must follow arcs.
        let mut graph = Graph::new_rust(true, false);
        for l in ["A", "B", "C", "D", "E"] {
            graph.add_test_node(l);
        }
        for (u, v) in [
            ("A", "B"),
            ("B", "C"),
            ("C", "A"),
            ("C", "E"),
            ("E", "D"),
            ("D", "B"),
        ] {
            graph.add_test_edge_by_label(u, v, None);
        }
        let arcs: FxHashSet<(u64, u64)> = graph.edges().iter().map(|&(_, u, v)| (u, v)).collect();
        let basis = directed_cycle_basis(&graph).unwrap();
        assert_eq!(basis.len(), 2); // m - n + p = 6 - 5 + 1
        for c in &basis {
            for i in 0..c.len() {
                assert!(
                    arcs.contains(&(c[i], c[(i + 1) % c.len()])),
                    "cycle {:?} breaks an arc",
                    c
                );
            }
        }
    }
}

/// Edge IDs of a minimum-weight feedback edge set: edges whose removal leaves no cycle.
///
/// Undirected graphs: the complement of a maximum spanning forest (Kruskal, heaviest first,
/// ties by edge ID), which is exact. Directed graphs: the local-ratio algorithm of Demetrescu
/// and Finocchi (2003) — find a cycle, lower every residual weight on it by the cycle's
/// minimum, remove the edges that reach zero, repeat — followed by putting removed edges
/// back, heaviest first, whenever that closes no cycle. Weights must be non-negative.
#[pyfunction]
#[pyo3(signature = (graph, weighted=true))]
pub fn feedback_edge_set(graph: &Graph, weighted: bool) -> PyResult<Vec<u64>> {
    let nodes = graph.get_node_ids();
    let idx: FxHashMap<u64, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut edges: Vec<(u64, usize, usize, f64)> = Vec::new();
    for e in graph.get_edges_internal() {
        let w = if weighted {
            e.weight.unwrap_or(1.0)
        } else {
            1.0
        };
        if w.is_nan() || w < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "feedback_edge_set() requires non-negative edge weights",
            ));
        }
        edges.push((e.id, idx[&e.source], idx[&e.target], w));
    }
    edges.sort_unstable_by_key(|e| e.0);
    let n = nodes.len();
    let mut out = if graph.is_directed() {
        directed_feedback(n, &edges)
    } else {
        let mut order: Vec<usize> = (0..edges.len()).collect();
        order.sort_by(|&a, &b| edges[b].3.total_cmp(&edges[a].3).then(a.cmp(&b)));
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut cut = Vec::new();
        for e in order {
            let (a, b) = (find(&mut parent, edges[e].1), find(&mut parent, edges[e].2));
            if a == b {
                cut.push(edges[e].0);
            } else {
                parent[a] = b;
            }
        }
        cut
    };
    out.sort_unstable();
    Ok(out)
}

/// A depth-first search for cycles among the live edges that picks up where it stopped. A
/// search from scratch would repeat the old one step for step until it reached the first edge
/// that has died since, so after edges die the search goes back to just before that edge
/// (`rewind`) instead of starting over. The cycles found are those a search from scratch would
/// find each time.
struct CycleSearch {
    /// 0 = unvisited, 1 = on the stack, 2 = finished
    state: Vec<u8>,
    via: Vec<usize>,
    /// position of each visited node in `visited`, and of each node on the stack in `stack`
    seen_at: Vec<usize>,
    depth: Vec<usize>,
    visited: Vec<usize>,
    stack: Vec<(usize, usize)>,
    root: usize,
}

impl CycleSearch {
    fn new(n: usize) -> Self {
        CycleSearch {
            state: vec![0; n],
            via: vec![usize::MAX; n],
            seen_at: vec![0; n],
            depth: vec![0; n],
            visited: Vec::new(),
            stack: Vec::new(),
            root: 0,
        }
    }

    fn visit(&mut self, v: usize, edge: usize, i: usize) {
        self.state[v] = 1;
        self.via[v] = edge;
        self.seen_at[v] = self.visited.len();
        self.visited.push(v);
        self.depth[v] = self.stack.len();
        self.stack.push((v, i));
    }

    /// The next directed cycle among the live edges, as edge indices (the closing edge first,
    /// then back along the stack), or `None` if there is none.
    fn next(
        &mut self,
        adj: &[Vec<usize>],
        edges: &[(u64, usize, usize, f64)],
        live: &[bool],
    ) -> Option<Vec<usize>> {
        let n = self.state.len();
        loop {
            if self.stack.is_empty() {
                while self.root < n && self.state[self.root] != 0 {
                    self.root += 1;
                }
                if self.root == n {
                    return None;
                }
                self.visit(self.root, usize::MAX, 0);
            }
            while let Some(&mut (v, ref mut i)) = self.stack.last_mut() {
                if *i == adj[v].len() {
                    self.state[v] = 2;
                    self.stack.pop();
                    continue;
                }
                let e = adj[v][*i];
                *i += 1;
                if !live[e] {
                    continue;
                }
                let w = edges[e].2;
                match self.state[w] {
                    0 => self.visit(w, e, 0),
                    1 => {
                        let mut cycle = vec![e];
                        let mut x = v;
                        while x != w {
                            cycle.push(self.via[x]);
                            x = edges[self.via[x]].1;
                        }
                        return Some(cycle);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Go back to just before the shallowest dead tree edge of the last cycle (whose top node
    /// is `top`), forgetting every node visited from there on. With none, the search goes on
    /// after the closing edge, already passed.
    fn rewind(&mut self, top: usize, live: &[bool]) {
        let Some(cut) =
            (self.depth[top] + 1..self.stack.len()).find(|&d| !live[self.via[self.stack[d].0]])
        else {
            return;
        };
        let from = self.seen_at[self.stack[cut].0];
        for &u in &self.visited[from..] {
            self.state[u] = 0;
        }
        self.visited.truncate(from);
        self.stack.truncate(cut);
    }
}

const NO_NODE: usize = usize::MAX;

/// A topological order of a DAG under edge insertions, as labels along a linked list (with
/// sentinels `n` and `n + 1` at the ends). Inserting `s -> t` against the order searches from
/// both ends at once, forward from `t` and backward from `s` over the nodes ordered between,
/// one node per side in turn: the two meeting means `t` reaches `s`, and one side running out
/// means it doesn't, and only that side's nodes move, past `s` or before `t` (the two-way
/// search of Haeupler et al., 2012). Labels have gaps; when one closes, the nodes after it are
/// spread out again over the shortest run that leaves room (Dietz and Sleator, 1987).
struct TopoOrder {
    label: Vec<u64>,
    prev: Vec<usize>,
    next: Vec<usize>,
    ahead: Vec<usize>,
    behind: Vec<usize>,
    stamp: usize,
}

impl TopoOrder {
    fn new(order: &[usize]) -> Self {
        let n = order.len();
        let (head, tail) = (n, n + 1);
        let mut chain = vec![head];
        chain.extend_from_slice(order);
        chain.push(tail);
        let mut t = TopoOrder {
            label: vec![0; n + 2],
            prev: vec![NO_NODE; n + 2],
            next: vec![NO_NODE; n + 2],
            ahead: vec![0; n],
            behind: vec![0; n],
            stamp: 0,
        };
        for (i, pair) in chain.windows(2).enumerate() {
            t.next[pair[0]] = pair[1];
            t.prev[pair[1]] = pair[0];
            t.label[pair[1]] = (i as u64 + 1) << 32;
        }
        t.label[tail] = u64::MAX;
        t
    }

    fn unlink(&mut self, v: usize) {
        let (p, q) = (self.prev[v], self.next[v]);
        self.next[p] = q;
        self.prev[q] = p;
    }

    /// Link the unlinked node `v` right after `x`.
    fn insert_after(&mut self, x: usize, v: usize) {
        loop {
            let q = self.next[x];
            let room = self.label[q] - self.label[x];
            if room >= 2 {
                self.label[v] = self.label[x] + (room / 2).min(1 << 32);
                self.prev[v] = x;
                self.next[v] = q;
                self.next[x] = v;
                self.prev[q] = v;
                return;
            }
            // The first j nodes after x whose labels span more than j^2 are spread evenly
            let mut y = q;
            let mut j: u128 = 1;
            while ((self.label[y] - self.label[x]) as u128) <= j * j {
                y = self.next[y];
                j += 1;
            }
            let step = (self.label[y] - self.label[x]) / j as u64;
            let mut z = q;
            let mut at = self.label[x];
            while z != y {
                at += step;
                self.label[z] = at;
                z = self.next[z];
            }
        }
    }

    /// Insert `s -> t` among the live edges (`adj` out, `radj` in) unless it closes a cycle,
    /// reordering as needed; `true` if it closes one.
    fn closes_cycle(
        &mut self,
        (s, t): (usize, usize),
        adj: &[Vec<usize>],
        radj: &[Vec<usize>],
        edges: &[(u64, usize, usize, f64)],
        live: &[bool],
    ) -> bool {
        if s == t {
            return true;
        }
        let (low, high) = (self.label[t], self.label[s]);
        if high < low {
            return false;
        }
        self.stamp += 1;
        let stamp = self.stamp;
        let mut forward = vec![t];
        let mut backward = vec![s];
        self.ahead[t] = stamp;
        self.behind[s] = stamp;
        let (mut fi, mut bi) = (0, 0);
        let (mut moving, after) = loop {
            let Some(&v) = forward.get(fi) else {
                break (forward, true);
            };
            fi += 1;
            for &f in &adj[v] {
                let w = edges[f].2;
                if !live[f] || self.ahead[w] == stamp {
                    continue;
                }
                if self.behind[w] == stamp {
                    return true;
                }
                if self.label[w] < high {
                    self.ahead[w] = stamp;
                    forward.push(w);
                }
            }
            let Some(&v) = backward.get(bi) else {
                break (backward, false);
            };
            bi += 1;
            for &f in &radj[v] {
                let w = edges[f].1;
                if !live[f] || self.behind[w] == stamp {
                    continue;
                }
                if self.ahead[w] == stamp {
                    return true;
                }
                if self.label[w] > low {
                    self.behind[w] = stamp;
                    backward.push(w);
                }
            }
        };
        // Everything t reaches goes right after s, or everything reaching s right before t,
        // in its old order
        moving.sort_unstable_by_key(|&v| self.label[v]);
        for &v in &moving {
            self.unlink(v);
        }
        let mut at = if after { s } else { self.prev[t] };
        for v in moving {
            self.insert_after(at, v);
            at = v;
        }
        false
    }
}

fn directed_feedback(n: usize, edges: &[(u64, usize, usize, f64)]) -> Vec<u64> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut radj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, e) in edges.iter().enumerate() {
        adj[e.1].push(i);
        radj[e.2].push(i);
    }
    let mut live = vec![true; edges.len()];
    let mut residual: Vec<f64> = edges.iter().map(|e| e.3).collect();
    let mut removed = Vec::new();
    let mut search = CycleSearch::new(n);
    while let Some(cycle) = search.next(&adj, edges, &live) {
        let low = cycle
            .iter()
            .map(|&e| residual[e])
            .fold(f64::INFINITY, f64::min);
        for &e in &cycle {
            residual[e] -= low;
            if residual[e] <= 0.0 {
                live[e] = false;
                removed.push(e);
            }
        }
        search.rewind(edges[cycle[0]].2, &live);
    }
    // Put edges back, heaviest first, where the target can't already reach the source. The
    // live edges form a DAG throughout, kept in a `TopoOrder` that starts from Kahn's algorithm.
    removed.sort_by(|&a, &b| edges[b].3.total_cmp(&edges[a].3).then(a.cmp(&b)));
    let mut indegree = vec![0usize; n];
    for (f, e) in edges.iter().enumerate() {
        if live[f] {
            indegree[e.2] += 1;
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut ready: Vec<usize> = (0..n).filter(|&v| indegree[v] == 0).collect();
    while let Some(v) = ready.pop() {
        order.push(v);
        for &f in &adj[v] {
            let w = edges[f].2;
            if live[f] {
                indegree[w] -= 1;
                if indegree[w] == 0 {
                    ready.push(w);
                }
            }
        }
    }
    let mut topo = TopoOrder::new(&order);
    let mut kept = Vec::new();
    for &e in &removed {
        let ends = (edges[e].1, edges[e].2);
        if topo.closes_cycle(ends, &adj, &radj, edges, &live) {
            kept.push(edges[e].0);
        } else {
            live[e] = true;
        }
    }
    kept
}

#[cfg(test)]
mod feedback_tests {
    use super::*;

    /// The search before `CycleSearch` and `closes_cycle`: a fresh DFS per cycle, a BFS per
    /// edge put back.
    fn rescanning(n: usize, edges: &[(u64, usize, usize, f64)]) -> Vec<u64> {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, e) in edges.iter().enumerate() {
            adj[e.1].push(i);
        }
        let mut live = vec![true; edges.len()];
        let mut residual: Vec<f64> = edges.iter().map(|e| e.3).collect();
        let mut removed = Vec::new();
        while let Some(cycle) = CycleSearch::new(n).next(&adj, edges, &live) {
            let low = cycle
                .iter()
                .map(|&e| residual[e])
                .fold(f64::INFINITY, f64::min);
            for &e in &cycle {
                residual[e] -= low;
                if residual[e] <= 0.0 {
                    live[e] = false;
                    removed.push(e);
                }
            }
        }
        removed.sort_by(|&a, &b| edges[b].3.total_cmp(&edges[a].3).then(a.cmp(&b)));
        let mut kept = Vec::new();
        for &e in &removed {
            let (s, t) = (edges[e].1, edges[e].2);
            let mut seen = vec![false; n];
            let mut queue = VecDeque::from([t]);
            seen[t] = true;
            let mut closes = s == t;
            while let (false, Some(v)) = (closes, queue.pop_front()) {
                for &f in &adj[v] {
                    let w = edges[f].2;
                    if live[f] && !seen[w] {
                        seen[w] = true;
                        closes |= w == s;
                        queue.push_back(w);
                    }
                }
            }
            if closes {
                kept.push(edges[e].0);
            } else {
                live[e] = true;
            }
        }
        kept
    }

    #[test]
    fn resumed_search_matches_rescanning() {
        let mut state = 7u64;
        let mut rand = |k: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % k as u64) as usize
        };
        for case in 0..20_000 {
            let n = 1 + rand(14);
            let m = rand(4 * n + 1);
            let edges: Vec<(u64, usize, usize, f64)> = (0..m)
                .map(|i| {
                    let w = match case % 3 {
                        0 => 1.0,
                        1 => (1 + rand(4)) as f64,
                        _ => rand(1000) as f64 / 7.0,
                    };
                    (i as u64, rand(n), rand(n), w)
                })
                .collect();
            assert_eq!(
                directed_feedback(n, &edges),
                rescanning(n, &edges),
                "case {case}"
            );
        }
    }
}
