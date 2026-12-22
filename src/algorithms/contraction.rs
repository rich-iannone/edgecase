//! Node contraction algorithms
//!
//! This module provides functions for contracting (merging) nodes in a graph.
//! Node contraction is useful for graph simplification, hierarchical analysis,
//! and creating quotient graphs.

use pyo3::prelude::*;
use rustc_hash::FxHashSet;

use crate::graph::{Edge, Graph, Node};

/// Contract two nodes into one, merging v into u.
///
/// All edges incident to v are redirected to u, and v is removed from the graph.
/// Self-loops may be created if there was an edge between u and v. Edges at u
/// that end up joining the same pair of nodes are collapsed into the first one.
///
/// # Arguments
/// * `graph` - The graph to modify
/// * `u` - The node to keep (target of contraction)
/// * `v` - The node to merge into u (will be removed)
/// * `self_loops` - Whether to preserve self-loops created by contraction
///
/// # Returns
/// A new graph with v contracted into u.
#[pyfunction]
#[pyo3(signature = (graph, u, v, self_loops = true))]
pub fn contract_nodes(
    py: Python<'_>,
    graph: &Graph,
    u: u64,
    v: u64,
    self_loops: bool,
) -> PyResult<Graph> {
    // Validate nodes exist
    if !graph.has_node_id(u) {
        return Err(pyo3::exceptions::PyKeyError::new_err(format!(
            "Node {} does not exist",
            u
        )));
    }
    if !graph.has_node_id(v) {
        return Err(pyo3::exceptions::PyKeyError::new_err(format!(
            "Node {} does not exist",
            v
        )));
    }
    if u == v {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot contract a node with itself",
        ));
    }

    // Create a new graph with same properties
    let mut new_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());

    // Copy all nodes except v
    for &node_id in graph.get_node_ids().iter() {
        if node_id != v {
            let label = graph.label_from_id(node_id).ok().flatten();
            let node = Node {
                id: node_id,
                label,
                // u keeps its own attributes; v's are dropped along with v
                attributes: crate::graph::copy_attrs(py, &graph.get_nodes()[&node_id].attributes),
                types: graph.get_nodes()[&node_id].types,
                time: graph.get_nodes()[&node_id].time.clone(),
            };
            new_graph.add_node_rust(node)?;
        }
    }

    // Process edges
    let mut added_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
    let edges_internal = graph.get_edges_internal();

    for edge in edges_internal {
        let mut source = edge.source;
        let mut target = edge.target;

        // Redirect edges from v to u
        if source == v {
            source = u;
        }
        if target == v {
            target = u;
        }

        // Skip self-loops if not wanted
        if source == target && !self_loops {
            continue;
        }

        // Edges at u that now join the same pair collapse into one; edges between
        // other nodes, parallel ones included, are left as they are
        if source == u || target == u {
            // For undirected graphs, normalize edge direction for deduplication
            let edge_key = if !graph.is_directed() && source > target {
                (target, source)
            } else {
                (source, target)
            };
            if !added_edges.insert(edge_key) {
                continue;
            }
        }

        // Create new edge, keeping the ID of the edge it came from
        let new_edge = Edge {
            id: edge.id,
            source,
            target,
            weight: edge.weight,
            attributes: crate::graph::copy_attrs(py, &edge.attributes),
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        };

        new_graph.add_edge_rust(new_edge)?;
    }

    Ok(new_graph)
}

/// Contract an edge by merging its endpoints.
///
/// Given an edge (u, v), merges v into u. This is equivalent to
/// `contract_nodes(u, v)` but takes an edge specification instead.
///
/// # Arguments
/// * `graph` - The graph to modify
/// * `u` - Source node of the edge to contract
/// * `v` - Target node of the edge to contract
/// * `self_loops` - Whether to preserve self-loops created by contraction
///
/// # Returns
/// A new graph with the edge contracted.
#[pyfunction]
#[pyo3(signature = (graph, u, v, self_loops = true))]
pub fn contracted_edge(
    py: Python<'_>,
    graph: &Graph,
    u: u64,
    v: u64,
    self_loops: bool,
) -> PyResult<Graph> {
    // Verify the edge exists
    let edges_internal = graph.get_edges_internal();
    let edge_exists = edges_internal.iter().any(|e| {
        (e.source == u && e.target == v) || (!graph.is_directed() && e.source == v && e.target == u)
    });

    if !edge_exists {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Edge ({}, {}) does not exist in the graph",
            u, v
        )));
    }

    // Delegate to contract_nodes
    contract_nodes(py, graph, u, v, self_loops)
}

/// Contract multiple nodes into a single node.
///
/// All nodes in the `nodes` list are merged into the first node in the list.
/// Edges between contracted nodes become self-loops (if self_loops=True).
///
/// # Arguments
/// * `graph` - The graph to modify
/// * `nodes` - List of node IDs to contract (first node is the target)
/// * `self_loops` - Whether to preserve self-loops created by contraction
///
/// # Returns
/// A new graph with all specified nodes contracted into one.
#[pyfunction]
#[pyo3(signature = (graph, nodes, self_loops = true))]
pub fn contract_nodes_multi(
    py: Python<'_>,
    graph: &Graph,
    nodes: Vec<u64>,
    self_loops: bool,
) -> PyResult<Graph> {
    if nodes.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Must specify at least one node to contract",
        ));
    }
    if nodes.len() == 1 {
        // Nothing to contract, return a copy
        return copy_graph(py, graph);
    }

    // Validate all nodes exist
    for &node_id in &nodes {
        if !graph.has_node_id(node_id) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node {} does not exist",
                node_id
            )));
        }
    }

    // Merge all nodes into the first one in a single pass, leaving the graph `contract_nodes()`
    // would give merging them one at a time. A repeated node fails as it would on its turn: the
    // target can't merge with itself, and any other node is gone by then
    let target = nodes[0];
    let mut merged: FxHashSet<u64> = FxHashSet::default();
    for &node in nodes.iter().skip(1) {
        if node == target {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot contract a node with itself",
            ));
        }
        if !merged.insert(node) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node {} does not exist",
                node
            )));
        }
    }

    // The nodes left keep their creation order
    let mut result = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    for &node_id in &creation_order(graph) {
        if !merged.contains(&node_id) {
            let node = Node {
                id: node_id,
                label: graph.label_from_id(node_id).ok().flatten(),
                attributes: crate::graph::copy_attrs(py, &graph.get_nodes()[&node_id].attributes),
                types: graph.get_nodes()[&node_id].types,
                time: graph.get_nodes()[&node_id].time.clone(),
            };
            result.add_node_rust(node)?;
        }
    }

    // Each edge ends up between its ends' final nodes. Edges at the target joining the same pair
    // collapse into the first of them in edge order (the one-at-a-time steps keep that one
    // through every step and drop the rest by the last), and every self-loop goes, unrelated
    // ones included, if self-loops aren't kept
    let mut added_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
    let at = |n: u64| if merged.contains(&n) { target } else { n };
    for edge in graph.get_edges_internal() {
        let (source, end) = (at(edge.source), at(edge.target));
        if source == end && !self_loops {
            continue;
        }
        if source == target || end == target {
            let edge_key = if !graph.is_directed() && source > end {
                (end, source)
            } else {
                (source, end)
            };
            if !added_edges.insert(edge_key) {
                continue;
            }
        }
        result.add_edge_rust(Edge {
            id: edge.id,
            source,
            target: end,
            weight: edge.weight,
            attributes: crate::graph::copy_attrs(py, &edge.attributes),
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        })?;
    }

    Ok(result)
}

/// Create a quotient graph from a partition of nodes.
///
/// Each block (set of nodes) in the partition becomes a single node in the
/// quotient graph. Edges between blocks in the original graph become edges
/// between the corresponding nodes in the quotient graph.
///
/// # Arguments
/// * `graph` - The graph to create quotient from
/// * `partition` - List of node ID lists, where each inner list is a block
///
/// # Returns
/// A new graph where each partition block is a single node.
#[pyfunction]
#[pyo3(signature = (graph, partition))]
pub fn quotient_graph(py: Python<'_>, graph: &Graph, partition: Vec<Vec<u64>>) -> PyResult<Graph> {
    // Validate partition covers all nodes exactly once
    let mut seen_nodes: FxHashSet<u64> = FxHashSet::default();
    for block in &partition {
        for &node in block {
            if !graph.has_node_id(node) {
                return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                    "Node {} does not exist",
                    node
                )));
            }
            if seen_nodes.contains(&node) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node {} appears in multiple partition blocks",
                    node
                )));
            }
            seen_nodes.insert(node);
        }
    }

    // Check all nodes are covered
    for &node_id in graph.get_node_ids().iter() {
        if !seen_nodes.contains(&node_id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node {} is not in any partition block",
                node_id
            )));
        }
    }

    // Create mapping from original nodes to block index
    let mut node_block_map: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::new();
    for (block_idx, block) in partition.iter().enumerate() {
        for &node in block {
            node_block_map.insert(node, block_idx);
        }
    }

    // Create quotient graph
    let mut quotient = Graph::new_rust(graph.is_directed(), graph.is_weighted());

    // Add one node per block (using block index + 1 as node ID for 1-indexing). Blocks are new
    // nodes, so instead of inheriting attributes each records the original node IDs it contains
    for (block_idx, block) in partition.iter().enumerate() {
        let attrs = pyo3::types::PyDict::new(py);
        let mut members = block.clone();
        members.sort_unstable();
        attrs.set_item("members", members)?;
        let node = Node {
            id: block_idx as u64 + 1,
            label: Some(format!("block_{}", block_idx)),
            attributes: Some(attrs.unbind()),
            types: 0,
            time: None,
        };
        quotient.add_node_rust(node)?;
    }

    // Add edges between blocks
    let mut added_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
    let edges_internal = graph.get_edges_internal();

    for edge in edges_internal {
        let source_block = *node_block_map.get(&edge.source).unwrap();
        let target_block = *node_block_map.get(&edge.target).unwrap();

        // Skip intra-block edges (they become nothing in quotient)
        if source_block == target_block {
            continue;
        }

        let source_node = source_block as u64 + 1;
        let target_node = target_block as u64 + 1;

        // Normalize for undirected graphs
        let edge_key = if !graph.is_directed() && source_node > target_node {
            (target_node, source_node)
        } else {
            (source_node, target_node)
        };

        // Avoid duplicate edges
        if added_edges.contains(&edge_key) {
            continue;
        }
        added_edges.insert(edge_key);

        // Create edge
        let new_edge = Edge {
            id: 0, // Auto-assigned
            source: source_node,
            target: target_node,
            weight: edge.weight,
            attributes: crate::graph::copy_attrs(py, &edge.attributes),
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        };

        quotient.add_edge_rust(new_edge)?;
    }

    Ok(quotient)
}

/// What `plot(reduce="communities")` draws of a graph: its nodes in blocks, and how many edges
/// run inside each block and between each pair of blocks.
///
/// `members` gives the blocks as `(node IDs, block of each)`, the blocks numbered from 0, and
/// nodes not in it are left out, with their edges. Without it, the blocks are the communities
/// that `Graph.cmty_louvain()` finds (with the same fixed seed), here on the graph taken as
/// undirected whatever its direction, at `resolution`.
///
/// Returns, for each block, its size, the edges inside it and its hub (the node ID of its
/// member with the most edge ends, the lowest ID on a tie); the pairs of blocks that
/// edges run between, as `(a, b, edges)`, sorted, with `a < b` unless the graph is directed;
/// the number of edges left out with their nodes; and the blocks, for a backdrop of the graph
/// (see `scene::draw_backdrop()`).
#[pyfunction]
#[pyo3(signature = (graph, members=None, resolution=1.0))]
#[allow(clippy::type_complexity)]
pub fn block_summary(
    py: Python<'_>,
    graph: &Graph,
    members: Option<(Vec<u64>, Vec<usize>)>,
    resolution: f64,
) -> PyResult<(
    Vec<u64>,
    Vec<u64>,
    Vec<u64>,
    Vec<(usize, usize, u64)>,
    u64,
    Blocks,
)> {
    let (ids, blocks) = blocks_of(graph, members, resolution)?;
    let k = blocks.iter().max().map_or(0, |&b| b + 1);
    let directed = graph.is_directed();
    let edges = graph.get_edges_internal();
    let (sizes, inside, hubs, links, left_out) = py.allow_threads(|| {
        let block_of: rustc_hash::FxHashMap<u64, usize> =
            ids.iter().copied().zip(blocks.iter().copied()).collect();
        let mut sizes = vec![0u64; k];
        for &b in &blocks {
            sizes[b] += 1;
        }
        let mut inside = vec![0u64; k];
        let mut ends: rustc_hash::FxHashMap<u64, u64> = rustc_hash::FxHashMap::default();
        let mut between: rustc_hash::FxHashMap<(usize, usize), u64> =
            rustc_hash::FxHashMap::default();
        let mut left_out = 0u64;
        for e in edges {
            let (Some(&a), Some(&b)) = (block_of.get(&e.source), block_of.get(&e.target)) else {
                left_out += 1;
                continue;
            };
            *ends.entry(e.source).or_insert(0) += 1;
            *ends.entry(e.target).or_insert(0) += 1;
            if a == b {
                inside[a] += 1;
            } else {
                let pair = if directed || a < b { (a, b) } else { (b, a) };
                *between.entry(pair).or_insert(0) += 1;
            }
        }
        // The hub of each block: the most edge ends, the lowest ID on a tie
        let mut hubs = vec![(0u64, 0u64, false); k];
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_unstable_by_key(|&i| ids[i]);
        for i in order {
            let (id, b) = (ids[i], blocks[i]);
            let n = ends.get(&id).copied().unwrap_or(0);
            let hub = &mut hubs[b];
            if !hub.2 || n > hub.1 {
                *hub = (id, n, true);
            }
        }
        let mut links: Vec<(usize, usize, u64)> =
            between.into_iter().map(|((a, b), n)| (a, b, n)).collect();
        links.sort_unstable();
        let hubs = hubs.into_iter().map(|h| h.0).collect();
        (sizes, inside, hubs, links, left_out)
    });
    Ok((sizes, inside, hubs, links, left_out, Blocks { ids, blocks }))
}

/// The blocks that `block_summary()` found, kept in Rust: the node IDs, and the block of each
#[pyclass(module = "edgecase._core")]
pub struct Blocks {
    pub ids: Vec<u64>,
    pub blocks: Vec<usize>,
}

/// The blocks of `block_summary()` and `walk_sample()`: `members` as given, `(node IDs, block of
/// each)`, or else the communities that `Graph.cmty_louvain()` finds at `resolution`.
fn blocks_of(
    graph: &Graph,
    members: Option<(Vec<u64>, Vec<usize>)>,
    resolution: f64,
) -> PyResult<(Vec<u64>, Vec<usize>)> {
    match members {
        Some((ids, blocks)) => {
            if ids.len() != blocks.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "members: as many blocks as node IDs",
                ));
            }
            Ok((ids, blocks))
        }
        None => Ok(crate::algorithms::community_detection::louvain_partition(
            graph, resolution, 42,
        )),
    }
}

/// How often the walk of `walk_sample()` jumps to a node of its block at random, rather than
/// taking an edge
const WALK_JUMP: f64 = 0.05;

/// Each part's share of `budget`, in proportion to its `size` by the largest remainders (the
/// first part first on a tie), after one for each part where `floor` is set, if those are no
/// more than `budget`. Each part's whole `size` where they all fit.
fn shares(size: &[usize], floor: &[bool], budget: usize) -> Vec<usize> {
    let total: usize = size.iter().sum();
    if total <= budget {
        return size.to_vec();
    }
    let mut share = vec![0usize; size.len()];
    if floor.iter().filter(|&&f| f).count() <= budget {
        for (s, &f) in floor.iter().enumerate() {
            share[s] = usize::from(f);
        }
    }
    let rest = budget - share.iter().sum::<usize>();
    let left: Vec<usize> = size.iter().zip(&share).map(|(&n, &f)| n - f).collect();
    let pool: usize = left.iter().sum();
    let mut remainders: Vec<(u128, usize)> = Vec::with_capacity(size.len());
    let mut given = 0;
    for (s, &n) in left.iter().enumerate() {
        let exact = rest as u128 * n as u128;
        let whole = (exact / pool as u128) as usize;
        share[s] += whole;
        given += whole;
        remainders.push((exact % pool as u128, s));
    }
    remainders.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    for &(_, s) in remainders.iter().take(rest - given) {
        share[s] += 1;
    }
    share
}

/// What `plot(reduce="sample")` draws of a graph: at most `budget` of its nodes, sampled in
/// strata, the blocks of `block_summary()`, for the subgraph they induce.
///
/// Each block keeps its share of the budget, in proportion to its size (by the largest
/// remainders), after one node for each block, so that every block shows, if there are no more
/// blocks than `budget`. Its nodes are those that a random walk (from `seed`) visits, taking the
/// block's edges, the graph taken as undirected, and jumping to a node of the block at random
/// with the odds of `WALK_JUMP`, or where it has no edge to take. A walk keeps the edges among the nodes it samples, where
/// sampling edges or nodes at random leaves a sparse graph's sample with hardly any. Nodes
/// outside the blocks are left out.
///
/// Returns the node IDs sampled, sorted, with the block of each, the blocks numbered from 0 for
/// the largest (the first numbered of those of a size); and the number of blocks and of nodes
/// left out.
#[pyfunction]
#[pyo3(signature = (graph, members=None, resolution=1.0, budget=2000, seed=42))]
#[allow(clippy::type_complexity)]
pub fn walk_sample(
    py: Python<'_>,
    graph: &Graph,
    members: Option<(Vec<u64>, Vec<usize>)>,
    resolution: f64,
    budget: usize,
    seed: u64,
) -> PyResult<(Vec<u64>, Vec<usize>, usize, usize)> {
    use rand::{Rng, SeedableRng};

    let (ids, blocks) = blocks_of(graph, members, resolution)?;
    let k = blocks.iter().max().map_or(0, |&b| b + 1);
    let (all, place, starts, ends) = undirected_adjacency(graph);
    Ok(py.allow_threads(|| {
        let mut block = vec![usize::MAX; all.len()];
        for (id, &b) in ids.iter().zip(&blocks) {
            if let Some(&v) = place.get(id) {
                block[v] = b;
            }
        }
        // The nodes of each block, in the order of their IDs
        let mut size = vec![0usize; k];
        for &b in block.iter().filter(|&&b| b != usize::MAX) {
            size[b] += 1;
        }
        let mut first = vec![0usize; k + 1];
        for b in 0..k {
            first[b + 1] = first[b] + size[b];
        }
        let mut fill = first.clone();
        let mut members = vec![0usize; first[k]];
        for (v, &b) in block.iter().enumerate() {
            if b != usize::MAX {
                members[fill[b]] = v;
                fill[b] += 1;
            }
        }
        let left_out = all.len() - first[k];

        let share = shares(&size, &vec![true; k], budget);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut taken = vec![false; all.len()];
        for b in 0..k {
            let pool = &members[first[b]..first[b + 1]];
            if share[b] == size[b] {
                for &v in pool {
                    taken[v] = true;
                }
                continue;
            }
            let mut count = 0;
            let mut at = pool[rng.gen_range(0..pool.len())];
            // Past this many steps, the block's nodes are taken in a random order instead
            let mut steps = 100 * share[b];
            while count < share[b] {
                if !taken[at] {
                    taken[at] = true;
                    count += 1;
                    continue;
                }
                if steps == 0 {
                    at = pool[rng.gen_range(0..pool.len())];
                    continue;
                }
                steps -= 1;
                let near = &ends[starts[at]..starts[at + 1]];
                if near.is_empty() || rng.gen::<f64>() < WALK_JUMP {
                    at = pool[rng.gen_range(0..pool.len())];
                } else {
                    let next = near[rng.gen_range(0..near.len())];
                    if block[next] == b {
                        at = next;
                    }
                }
            }
        }

        // The blocks by size, the largest first
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by_key(|&b| (std::cmp::Reverse(size[b]), b));
        let mut rank = vec![0usize; k];
        for (r, &b) in order.iter().enumerate() {
            rank[b] = r;
        }
        let kept: Vec<u64> = (0..all.len())
            .filter(|&v| taken[v])
            .map(|v| all[v])
            .collect();
        let ranks = (0..all.len())
            .filter(|&v| taken[v])
            .map(|v| rank[block[v]])
            .collect();
        (kept, ranks, k, left_out)
    }))
}

/// The node IDs of `graph`, sorted, and the place of each in that order, with its edges as an
/// adjacency of those places (`starts[v]..starts[v + 1]` of `ends`), each edge taken both ways
/// whatever the graph's direction, a parallel edge as often as it runs, and self-loops left out.
#[allow(clippy::type_complexity)]
pub(crate) fn undirected_adjacency(
    graph: &Graph,
) -> (
    Vec<u64>,
    rustc_hash::FxHashMap<u64, usize>,
    Vec<usize>,
    Vec<usize>,
) {
    let mut ids = graph.get_node_ids();
    ids.sort_unstable();
    let place: rustc_hash::FxHashMap<u64, usize> =
        ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let pairs: Vec<(usize, usize)> = graph
        .get_edges_internal()
        .iter()
        .filter(|e| e.source != e.target)
        .filter_map(|e| Some((*place.get(&e.source)?, *place.get(&e.target)?)))
        .collect();
    let mut starts = vec![0usize; ids.len() + 1];
    for &(s, t) in &pairs {
        starts[s + 1] += 1;
        starts[t + 1] += 1;
    }
    for v in 0..ids.len() {
        starts[v + 1] += starts[v];
    }
    let mut next = starts.clone();
    let mut ends = vec![0usize; starts[ids.len()]];
    for &(s, t) in &pairs {
        ends[next[s]] = t;
        next[s] += 1;
        ends[next[t]] = s;
        next[t] += 1;
    }
    (ids, place, starts, ends)
}

/// The coreness of each node of the adjacency (as `undirected_adjacency()` gives it): the
/// largest `k` of a k-core it is in, by Batagelj and Zaversnik's peeling, in time linear in the
/// edges.
fn coreness_of(starts: &[usize], ends: &[usize]) -> Vec<usize> {
    let n = starts.len() - 1;
    let mut degree: Vec<usize> = (0..n).map(|v| starts[v + 1] - starts[v]).collect();
    let top = degree.iter().copied().max().unwrap_or(0);
    // The nodes in order of degree, with where each degree's run starts
    let mut first = vec![0usize; top + 1];
    for &d in &degree {
        first[d] += 1;
    }
    let mut at = 0;
    for slot in first.iter_mut() {
        let count = *slot;
        *slot = at;
        at += count;
    }
    let mut pos = vec![0usize; n];
    let mut order = vec![0usize; n];
    let mut fill = first.clone();
    for v in 0..n {
        pos[v] = fill[degree[v]];
        order[pos[v]] = v;
        fill[degree[v]] += 1;
    }
    for i in 0..n {
        let v = order[i];
        for &u in &ends[starts[v]..starts[v + 1]] {
            if degree[u] > degree[v] {
                // Move u to the front of its degree's run, then into the run below
                let du = degree[u];
                let (pu, pw) = (pos[u], first[du]);
                let w = order[pw];
                if u != w {
                    order.swap(pu, pw);
                    pos[u] = pw;
                    pos[w] = pu;
                }
                first[du] += 1;
                degree[u] -= 1;
            }
        }
    }
    degree
}

/// What `plot(reduce="core")` draws of a graph: the node IDs of its k-core, the largest subgraph
/// in which each node has `k` edges or more to the others, with the graph taken as undirected
/// and a parallel edge counted as often as it runs.
///
/// With `k` left out, it is the smallest whose core has at most `budget` nodes and edges in all
/// (the edges inside it, self-loops too), or the largest core where none does. Returns `k`, the
/// largest `k` of any core, and the core's node IDs, sorted.
#[pyfunction]
#[pyo3(signature = (graph, k=None, budget=20_000))]
pub fn core_nodes(
    py: Python<'_>,
    graph: &Graph,
    k: Option<usize>,
    budget: usize,
) -> PyResult<(usize, usize, Vec<u64>)> {
    let (ids, place, starts, ends) = undirected_adjacency(graph);
    let edges = graph.get_edges_internal();
    let (k, top, core) = py.allow_threads(|| {
        let core = coreness_of(&starts, &ends);
        let top = core.iter().copied().max().unwrap_or(0);
        let k = k.unwrap_or_else(|| {
            // The nodes and edges of each coreness, an edge's that of its lower end, and then
            // those of each core, from the largest down
            let mut size = vec![0usize; top + 2];
            for &c in &core {
                size[c] += 1;
            }
            for e in edges {
                if let (Some(&s), Some(&t)) = (place.get(&e.source), place.get(&e.target)) {
                    size[core[s].min(core[t])] += 1;
                }
            }
            for c in (0..=top).rev() {
                size[c] += size[c + 1];
            }
            (0..=top).find(|&c| size[c] <= budget).unwrap_or(top)
        });
        (k, top, core)
    });
    if k > top {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "reduce: no core has k={k}; the largest is k={top}"
        )));
    }
    let kept = ids
        .iter()
        .zip(&core)
        .filter(|&(_, &c)| c >= k)
        .map(|(&id, _)| id)
        .collect();
    Ok((k, top, kept))
}

/// What `Graph.plot_profile()` draws of a graph, taken as undirected as `core_nodes()` takes it:
/// how many nodes have each degree (their edges to other nodes) and each coreness, as lists
/// indexed by the degree and by the coreness, and how many connected components have each size,
/// as `(size, count)` pairs from the smallest size up.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn profile_counts(
    py: Python<'_>,
    graph: &Graph,
) -> (Vec<usize>, Vec<(usize, usize)>, Vec<usize>) {
    let (_, _, starts, ends) = undirected_adjacency(graph);
    py.allow_threads(|| {
        let n = starts.len() - 1;
        let tally = |values: &mut dyn Iterator<Item = usize>| {
            let mut counts: Vec<usize> = Vec::new();
            for v in values {
                if v >= counts.len() {
                    counts.resize(v + 1, 0);
                }
                counts[v] += 1;
            }
            counts
        };
        let degrees = tally(&mut (0..n).map(|v| starts[v + 1] - starts[v]));
        // Each component's size, by a search from each node that none before it reached
        let mut sizes: rustc_hash::FxHashMap<usize, usize> = rustc_hash::FxHashMap::default();
        let mut seen = vec![false; n];
        let mut stack = Vec::new();
        for root in 0..n {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            stack.push(root);
            let mut size = 0;
            while let Some(v) = stack.pop() {
                size += 1;
                for &u in &ends[starts[v]..starts[v + 1]] {
                    if !seen[u] {
                        seen[u] = true;
                        stack.push(u);
                    }
                }
            }
            *sizes.entry(size).or_insert(0) += 1;
        }
        let mut components: Vec<(usize, usize)> = sizes.into_iter().collect();
        components.sort_unstable();
        let cores = tally(&mut coreness_of(&starts, &ends).into_iter());
        (degrees, components, cores)
    })
}

/// What `plot(reduce="ego")` draws of a graph: the node IDs within `radius` edges of `centers`,
/// following edges either way, sorted. With no centers, the center is the node with the most
/// edges to others (the lowest ID on a tie). Returns the centers and the node IDs.
#[pyfunction]
#[pyo3(signature = (graph, centers, radius=1))]
pub fn ego_nodes(
    py: Python<'_>,
    graph: &Graph,
    centers: Vec<u64>,
    radius: usize,
) -> PyResult<(Vec<u64>, Vec<u64>)> {
    let (ids, place, starts, ends) = undirected_adjacency(graph);
    let mut frontier: Vec<usize> = Vec::with_capacity(centers.len());
    for &id in &centers {
        let Some(&v) = place.get(&id) else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "reduce: no node has the ID {id}"
            )));
        };
        frontier.push(v);
    }
    if frontier.is_empty() && !ids.is_empty() {
        let degree = |v: usize| starts[v + 1] - starts[v];
        frontier.push((0..ids.len()).fold(0, |b, v| if degree(v) > degree(b) { v } else { b }));
    }
    let centers = frontier.iter().map(|&v| ids[v]).collect();
    let kept = py.allow_threads(|| {
        let mut seen = vec![false; ids.len()];
        for &v in &frontier {
            seen[v] = true;
        }
        for _ in 0..radius {
            let mut next = Vec::new();
            for &v in &frontier {
                for &u in &ends[starts[v]..starts[v + 1]] {
                    if !seen[u] {
                        seen[u] = true;
                        next.push(u);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        ids.iter()
            .zip(&seen)
            .filter(|&(_, &s)| s)
            .map(|(&id, _)| id)
            .collect()
    });
    Ok((centers, kept))
}

/// The node IDs of `graph` in their creation order, any missing from the log last
fn creation_order(graph: &Graph) -> Vec<u64> {
    let mut order = graph.live_node_creation_order();
    if order.len() < graph.num_nodes() {
        let logged: FxHashSet<u64> = order.iter().copied().collect();
        let missing = graph
            .get_node_ids()
            .into_iter()
            .filter(|id| !logged.contains(id));
        order.extend(missing);
    }
    order
}

/// Helper function to create a copy of a graph
fn copy_graph(py: Python<'_>, graph: &Graph) -> PyResult<Graph> {
    let mut new_graph = Graph::new_rust(graph.is_directed(), graph.is_weighted());

    // Copy nodes, in their creation order
    for &node_id in &creation_order(graph) {
        let label = graph.label_from_id(node_id).ok().flatten();
        let node = Node {
            id: node_id,
            label,
            attributes: crate::graph::copy_attrs(py, &graph.get_nodes()[&node_id].attributes),
            types: graph.get_nodes()[&node_id].types,
            time: graph.get_nodes()[&node_id].time.clone(),
        };
        new_graph.add_node_rust(node)?;
    }

    // Copy edges, keeping their IDs
    for edge in graph.get_edges_internal() {
        let new_edge = Edge {
            id: edge.id,
            source: edge.source,
            target: edge.target,
            weight: edge.weight,
            attributes: crate::graph::copy_attrs(py, &edge.attributes),
            types: edge.types,
            time: edge.time.clone(),
            key: edge.key.clone(),
        };
        new_graph.add_edge_rust(new_edge)?;
    }

    Ok(new_graph)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_graph() -> Graph {
        let mut graph = Graph::new_rust(false, false);
        // Create a simple path: 1 - 2 - 3 - 4
        for i in 1u64..=4 {
            let node = Node {
                id: i,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            };
            graph.add_node_rust(node).unwrap();
        }

        // Add edges
        let edges = [(1u64, 2u64), (2, 3), (3, 4)];
        for (s, t) in edges {
            let edge = Edge {
                id: 0,
                source: s,
                target: t,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            };
            graph.add_edge_rust(edge).unwrap();
        }

        graph
    }

    #[test]
    fn test_contract_nodes_basic() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Contract nodes 2 and 3
            let result = contract_nodes(py, &graph, 2, 3, true).unwrap();

            // Should have 3 nodes: 1, 2, 4
            assert_eq!(result.num_nodes(), 3);
            assert!(result.has_node_id(1));
            assert!(result.has_node_id(2));
            assert!(!result.has_node_id(3)); // 3 is merged into 2
            assert!(result.has_node_id(4));

            // Should have edges 1-2 and 2-4, plus the self-loop 2-2 from the
            // contracted 2-3 edge (self_loops=true, the documented behavior)
            assert_eq!(result.num_edges(), 3);
            let self_loops = result
                .get_edges_internal()
                .iter()
                .filter(|e| e.source == e.target)
                .count();
            assert_eq!(self_loops, 1);
        });
    }

    #[test]
    fn test_contract_nodes_creates_self_loop() {
        Python::with_gil(|py| {
            let mut graph = Graph::new_rust(false, false);
            // Triangle: 1-2-3-1
            for i in 1u64..=3 {
                let node = Node {
                    id: i,
                    label: None,
                    attributes: None,
                    types: 0,
                    time: None,
                };
                graph.add_node_rust(node).unwrap();
            }
            let edges = [(1u64, 2u64), (2, 3), (3, 1)];
            for (s, t) in edges {
                let edge = Edge {
                    id: 0,
                    source: s,
                    target: t,
                    weight: None,
                    attributes: None,
                    types: 0,
                    time: None,
                    key: None,
                };
                graph.add_edge_rust(edge).unwrap();
            }

            // Contract 1 and 2 (with self_loops=true)
            let result = contract_nodes(py, &graph, 1, 2, true).unwrap();

            // Should have 2 nodes: 1, 3
            assert_eq!(result.num_nodes(), 2);

            // Check for self-loop
            let edges = result.get_edges_internal();
            let self_loop_count = edges.iter().filter(|e| e.source == e.target).count();
            assert_eq!(self_loop_count, 1);
        });
    }

    #[test]
    fn test_contract_nodes_no_self_loops() {
        Python::with_gil(|py| {
            let mut graph = Graph::new_rust(false, false);
            // Triangle: 1-2-3-1
            for i in 1u64..=3 {
                let node = Node {
                    id: i,
                    label: None,
                    attributes: None,
                    types: 0,
                    time: None,
                };
                graph.add_node_rust(node).unwrap();
            }
            let edges = [(1u64, 2u64), (2, 3), (3, 1)];
            for (s, t) in edges {
                let edge = Edge {
                    id: 0,
                    source: s,
                    target: t,
                    weight: None,
                    attributes: None,
                    types: 0,
                    time: None,
                    key: None,
                };
                graph.add_edge_rust(edge).unwrap();
            }

            // Contract 1 and 2 (with self_loops=false)
            let result = contract_nodes(py, &graph, 1, 2, false).unwrap();

            // No self-loops
            let edges = result.get_edges_internal();
            let self_loop_count = edges.iter().filter(|e| e.source == e.target).count();
            assert_eq!(self_loop_count, 0);
        });
    }

    #[test]
    fn test_contracted_edge() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Contract edge (2, 3)
            let result = contracted_edge(py, &graph, 2, 3, true).unwrap();

            // Same as contract_nodes(2, 3)
            assert_eq!(result.num_nodes(), 3);
            assert!(!result.has_node_id(3));
        });
    }

    #[test]
    fn test_contracted_edge_invalid() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Try to contract non-existent edge
            let result = contracted_edge(py, &graph, 1, 4, true);
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_contract_nodes_multi() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Contract nodes 2, 3, 4 into 2
            let result = contract_nodes_multi(py, &graph, vec![2, 3, 4], true).unwrap();

            // Should have 2 nodes: 1 and 2
            assert_eq!(result.num_nodes(), 2);
            assert!(result.has_node_id(1));
            assert!(result.has_node_id(2));
        });
    }

    #[test]
    fn test_quotient_graph() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Partition: {1, 2} and {3, 4}
            let partition = vec![vec![1, 2], vec![3, 4]];
            let quotient = quotient_graph(py, &graph, partition).unwrap();

            // Should have 2 nodes (one per block)
            assert_eq!(quotient.num_nodes(), 2);

            // Should have 1 edge (between the two blocks, from edge 2-3)
            assert_eq!(quotient.num_edges(), 1);
        });
    }

    #[test]
    fn test_quotient_graph_invalid_partition() {
        Python::with_gil(|py| {
            let graph = create_test_graph();

            // Node appears twice
            let partition = vec![vec![1, 2], vec![2, 3, 4]];
            let result = quotient_graph(py, &graph, partition);
            assert!(result.is_err());

            // Missing node
            let partition = vec![vec![1, 2], vec![3]]; // missing 4
            let result = quotient_graph(py, &graph, partition);
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_coreness_of_a_triangle_with_a_tail() {
        // A triangle 1-2-3 with a path 3-4-5 off it, and a loop at 5 left out
        let mut graph = create_test_graph();
        graph
            .add_node_rust(Node {
                id: 5,
                label: None,
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        for (s, t) in [(1u64, 3u64), (4, 5), (5, 5)] {
            let edge = Edge {
                id: 0,
                source: s,
                target: t,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            };
            graph.add_edge_rust(edge).unwrap();
        }
        let (ids, _, starts, ends) = undirected_adjacency(&graph);
        assert_eq!(ids, vec![1, 2, 3, 4, 5]);
        assert_eq!(coreness_of(&starts, &ends), vec![2, 2, 2, 1, 1]);
    }

    #[test]
    fn test_shares() {
        let all = [true; 3];
        // Whole where they fit
        assert_eq!(shares(&[5, 3, 1], &all, 9), vec![5, 3, 1]);
        // One each, then the other 3 in proportion to the 6, 1 and 0 left
        assert_eq!(shares(&[7, 2, 1], &all, 6), vec![4, 1, 1]);
        // A tie goes to the first
        assert_eq!(shares(&[4, 4, 4], &all, 4), vec![2, 1, 1]);
        // No floors where there are more parts than the budget
        assert_eq!(shares(&[7, 2, 1], &all, 2), vec![2, 0, 0]);
        assert_eq!(shares(&[7, 2, 1], &[false, true, false], 3), vec![2, 1, 0]);
    }
}
