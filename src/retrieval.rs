//! The walks behind `Graph.retrieve()`, which gathers the part of a graph that a question is
//! about, starting from the nodes found for it (the seeds).
//!
//! Every walk follows the edges `mode` allows (out-edges, in-edges or both on a directed graph,
//! every edge on an undirected one) and, when `rels` is given, only the edges whose `rel` is one
//! of them. Neighbours are visited in edge creation order, out-edges first, so ties always go the
//! same way.

use crate::graph::{copy_attrs, Edge, Graph, Node};
use crate::utils::require_named_edge_weight;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::VecDeque;

/// The most rounds of personalized PageRank, and the change in the scores (summed over the
/// nodes) small enough to stop at
const PAGERANK_ROUNDS: usize = 100;
const PAGERANK_TOLERANCE: f64 = 1e-9;

/// The edges a walk may take from a node
struct Walk<'g, 'py> {
    graph: &'g Graph,
    py: Python<'py>,
    out: bool,
    inward: bool,
    rels: Option<FxHashSet<String>>,
    rel_key: Bound<'py, PyString>,
    /// What `allowed()` found for each edge it was asked about, since a walk asks about most
    /// edges from both ends
    seen: RefCell<FxHashMap<u64, bool>>,
}

impl<'g, 'py> Walk<'g, 'py> {
    fn new(
        py: Python<'py>,
        graph: &'g Graph,
        mode: &str,
        rels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let undirected = !graph.is_directed();
        let (out, inward) = match mode {
            "out" => (true, undirected),
            "in" => (undirected, true),
            "all" => (true, true),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "mode= must be 'out', 'in' or 'all'; got {mode:?}"
                )))
            }
        };
        Ok(Walk {
            graph,
            py,
            out,
            inward,
            rels: rels.map(|rels| rels.into_iter().collect()),
            rel_key: PyString::new(py, "rel"),
            seen: RefCell::new(FxHashMap::default()),
        })
    }

    /// Whether the walk may take this edge: any edge without `rels`, and otherwise an edge whose
    /// `rel` is one of them (or, for a list of `rel`s, includes one)
    fn allowed(&self, edge_id: u64) -> PyResult<bool> {
        let Some(rels) = &self.rels else {
            return Ok(true);
        };
        if let Some(&found) = self.seen.borrow().get(&edge_id) {
            return Ok(found);
        }
        let found = self.has_rel(rels, edge_id)?;
        self.seen.borrow_mut().insert(edge_id, found);
        Ok(found)
    }

    fn has_rel(&self, rels: &FxHashSet<String>, edge_id: u64) -> PyResult<bool> {
        let Some(attrs) = self
            .graph
            .edge_by_id(edge_id)
            .and_then(|edge| edge.attributes.as_ref())
        else {
            return Ok(false);
        };
        let Some(value) = attrs.bind(self.py).get_item(&self.rel_key)? else {
            return Ok(false);
        };
        let is_one = |value: &Bound<'_, PyAny>| {
            value
                .downcast::<PyString>()
                .ok()
                .and_then(|rel| rel.to_str().ok())
                .is_some_and(|rel| rels.contains(rel))
        };
        if let Ok(list) = value.downcast::<PyList>() {
            return Ok(list.iter().any(|item| is_one(&item)));
        }
        Ok(is_one(&value))
    }

    /// `(edge ID, neighbour)` for each edge the walk may take from `node`, with a self-loop once
    fn steps(&self, node: u64) -> PyResult<Vec<(u64, u64)>> {
        let mut steps = Vec::new();
        if self.out {
            for &(edge, other) in self.graph.out_pairs(node) {
                if self.allowed(edge)? {
                    steps.push((edge, other));
                }
            }
        }
        if self.inward {
            for &(edge, other) in self.graph.in_pairs(node) {
                if !(self.out && other == node) && self.allowed(edge)? {
                    steps.push((edge, other));
                }
            }
        }
        Ok(steps)
    }
}

/// What a breadth-first walk reached: each node's distance in edges, and the edge and node it was
/// first reached from
struct Reached {
    distance: FxHashMap<u64, usize>,
    parent: FxHashMap<u64, (u64, u64)>,
}

impl Reached {
    /// The nodes from the start to `node`, and the edges between them
    fn path_to(&self, node: u64) -> (Vec<u64>, Vec<u64>) {
        let mut nodes = vec![node];
        let mut edges = Vec::new();
        let mut at = node;
        while let Some(&(edge, previous)) = self.parent.get(&at) {
            edges.push(edge);
            nodes.push(previous);
            at = previous;
        }
        nodes.reverse();
        edges.reverse();
        (nodes, edges)
    }
}

/// A breadth-first walk from all of `starts` at once, no further than `max_depth` edges, which
/// stops once it has reached every node of `wanted`
fn breadth_first(
    walk: &Walk,
    starts: &[u64],
    max_depth: Option<usize>,
    mut wanted: FxHashSet<u64>,
) -> PyResult<Reached> {
    let mut reached = Reached {
        distance: FxHashMap::default(),
        parent: FxHashMap::default(),
    };
    let mut queue = VecDeque::new();
    for &start in starts {
        if reached.distance.insert(start, 0).is_none() {
            wanted.remove(&start);
            queue.push_back(start);
        }
    }
    while let Some(node) = queue.pop_front() {
        if wanted.is_empty() {
            break;
        }
        let depth = reached.distance[&node];
        if max_depth.is_some_and(|max| depth >= max) {
            continue;
        }
        for (edge, other) in walk.steps(node)? {
            if let Entry::Vacant(slot) = reached.distance.entry(other) {
                slot.insert(depth + 1);
                reached.parent.insert(other, (edge, node));
                wanted.remove(&other);
                queue.push_back(other);
            }
        }
    }
    Ok(reached)
}

/// Each node within `hops` edges of the seeds, with its distance from the nearest, in the order
/// a breadth-first walk from all the seeds at once reaches them (the seeds first).
#[pyfunction]
#[pyo3(signature = (graph, seeds, hops, mode, rels=None))]
pub fn retrieval_hops(
    py: Python<'_>,
    graph: &Graph,
    seeds: Vec<u64>,
    hops: usize,
    mode: &str,
    rels: Option<Vec<String>>,
) -> PyResult<Vec<(u64, usize)>> {
    let walk = Walk::new(py, graph, mode, rels)?;
    let mut distance: FxHashMap<u64, usize> = FxHashMap::default();
    let mut found = Vec::new();
    let mut queue = VecDeque::new();
    for seed in seeds {
        if distance.insert(seed, 0).is_none() {
            found.push((seed, 0));
            queue.push_back(seed);
        }
    }
    while let Some(node) = queue.pop_front() {
        let depth = distance[&node];
        if depth >= hops {
            continue;
        }
        for (_, other) in walk.steps(node)? {
            if let Entry::Vacant(slot) = distance.entry(other) {
                slot.insert(depth + 1);
                found.push((other, depth + 1));
                queue.push_back(other);
            }
        }
    }
    Ok(found)
}

/// Personalized PageRank from the seeds, each restarting the walk in proportion to its score.
///
/// From each node the walk takes one of the edges `mode` allows, in proportion to its `weight`
/// (each the same without one), and with probability `1 - damping` it starts again from a seed.
/// A node with no edge to take sends the walk back to the seeds. Returns the nodes with a score
/// above 0, in ID order; the scores add up to 1.
#[pyfunction]
#[pyo3(signature = (graph, seeds, damping, mode, rels=None, weight=None))]
pub fn retrieval_pagerank(
    py: Python<'_>,
    graph: &Graph,
    seeds: Vec<(u64, f64)>,
    damping: f64,
    mode: &str,
    rels: Option<Vec<String>>,
    weight: Option<&str>,
) -> PyResult<Vec<(u64, f64)>> {
    let walk = Walk::new(py, graph, mode, rels)?;
    let ids = graph.sorted_node_ids();
    let index: FxHashMap<u64, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let n = ids.len();

    // The steps from each node, as offsets into `to` and `share`, each with its share of the
    // node's total weight
    let mut start = Vec::with_capacity(n + 1);
    start.push(0);
    let mut to: Vec<usize> = Vec::new();
    let mut share: Vec<f64> = Vec::new();
    for &id in &ids {
        let first = to.len();
        let mut total = 0.0;
        for (edge_id, other) in walk.steps(id)? {
            let w = match weight {
                None => 1.0,
                Some(name) => {
                    let edge = graph
                        .edge_by_id(edge_id)
                        .expect("a step's edge is in the graph");
                    let w = require_named_edge_weight(py, edge, name, "weight")?;
                    if !(w.is_finite() && w >= 0.0) {
                        return Err(PyValueError::new_err(format!(
                            "weight= must name non-negative numbers; edge {} ({} -> {}) has {}",
                            edge.id, edge.source, edge.target, w
                        )));
                    }
                    w
                }
            };
            to.push(index[&other]);
            share.push(w);
            total += w;
        }
        if total > 0.0 {
            for s in &mut share[first..] {
                *s /= total;
            }
        } else {
            // Edges that all weigh 0 lead nowhere
            to.truncate(first);
            share.truncate(first);
        }
        start.push(to.len());
    }

    let total: f64 = seeds.iter().map(|&(_, score)| score).sum();
    let mut restart = vec![0.0; n];
    for &(id, score) in &seeds {
        restart[index[&id]] += score / total;
    }

    let scores = py.allow_threads(|| {
        let mut scores = restart.clone();
        for _ in 0..PAGERANK_ROUNDS {
            let mut next = vec![0.0; n];
            let mut stuck = 0.0;
            for u in 0..n {
                let mass = scores[u];
                if mass == 0.0 {
                    continue;
                }
                if start[u] == start[u + 1] {
                    stuck += mass;
                    continue;
                }
                for k in start[u]..start[u + 1] {
                    next[to[k]] += damping * mass * share[k];
                }
            }
            let back = (1.0 - damping) + damping * stuck;
            for (value, r) in next.iter_mut().zip(&restart) {
                *value += back * r;
            }
            let change: f64 = scores.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
            scores = next;
            if change < PAGERANK_TOLERANCE {
                break;
            }
        }
        scores
    });
    Ok(ids
        .into_iter()
        .zip(scores)
        .filter(|&(_, score)| score > 0.0)
        .collect())
}

/// A prize-collecting Steiner tree on the seeds, grown greedily, with each edge costing `cost`.
///
/// `prizes` is the seeds with their prizes, best first; the tree starts at the first. Each round
/// it reaches out from the whole tree, breadth first, and adds the path to the seed whose prize
/// most exceeds the cost of the path's edges (the nearer and then the earlier seed, on a tie).
/// It stops when no seed is worth its path. Returns what each round added: the tree node the
/// path starts from (`None` for the first seed), the path's new nodes and its edges.
#[pyfunction]
#[pyo3(signature = (graph, prizes, cost, mode, rels=None))]
#[allow(clippy::type_complexity)]
pub fn retrieval_steiner(
    py: Python<'_>,
    graph: &Graph,
    prizes: Vec<(u64, f64)>,
    cost: f64,
    mode: &str,
    rels: Option<Vec<String>>,
) -> PyResult<Vec<(Option<u64>, Vec<u64>, Vec<u64>)>> {
    let walk = Walk::new(py, graph, mode, rels)?;
    let Some(&(root, _)) = prizes.first() else {
        return Ok(Vec::new());
    };
    let mut tree = vec![root];
    let mut in_tree: FxHashSet<u64> = FxHashSet::from_iter([root]);
    let mut grown = vec![(None, vec![root], Vec::new())];
    // (place in `prizes`, node, prize) for the seeds not yet in the tree
    let mut left: Vec<(usize, u64, f64)> = prizes
        .iter()
        .enumerate()
        .filter(|&(_, &(node, prize))| prize > 0.0 && node != root)
        .map(|(place, &(node, prize))| (place, node, prize))
        .collect();
    loop {
        left.retain(|&(_, node, _)| !in_tree.contains(&node));
        let Some(best_prize) = left
            .iter()
            .map(|&(_, _, prize)| prize)
            .max_by(f64::total_cmp)
        else {
            break;
        };
        // A path of more edges than this costs more than any prize left is worth
        let max_depth =
            (cost > 0.0).then(|| (best_prize / cost).ceil().min(usize::MAX as f64) as usize);
        let wanted = left.iter().map(|&(_, node, _)| node).collect();
        let reached = breadth_first(&walk, &tree, max_depth, wanted)?;
        let mut best: Option<(f64, usize, usize, u64)> = None;
        for &(place, node, prize) in &left {
            let Some(&depth) = reached.distance.get(&node) else {
                continue;
            };
            let gain = prize - cost * depth as f64;
            let better =
                best.is_none_or(|(g, d, p, _)| gain > g || (gain == g && (depth, place) < (d, p)));
            if gain > 0.0 && better {
                best = Some((gain, depth, place, node));
            }
        }
        let Some((_, _, _, node)) = best else {
            break;
        };
        let (nodes, edges) = reached.path_to(node);
        let added = nodes[1..].to_vec();
        for &n in &added {
            in_tree.insert(n);
            tree.push(n);
        }
        grown.push((Some(nodes[0]), added, edges));
    }
    Ok(grown)
}

/// A shortest path (fewest edges) between each pair of seeds, as `(i, j, nodes, edges)` for the
/// seeds at `i < j`, with the nodes in walking order. Where the walk is one way, the shorter of
/// the paths from `i` to `j` and from `j` to `i` (from `i`, on a tie). Pairs with no path are
/// left out.
#[pyfunction]
#[pyo3(signature = (graph, seeds, mode, rels=None))]
#[allow(clippy::type_complexity)]
pub fn retrieval_paths(
    py: Python<'_>,
    graph: &Graph,
    seeds: Vec<u64>,
    mode: &str,
    rels: Option<Vec<String>>,
) -> PyResult<Vec<(usize, usize, Vec<u64>, Vec<u64>)>> {
    let walk = Walk::new(py, graph, mode, rels)?;
    let both_ways = walk.out && walk.inward;
    let mut walks = Vec::with_capacity(seeds.len());
    for (i, &seed) in seeds.iter().enumerate() {
        // Both ways, a pair's path is found from its first seed only
        let wanted: FxHashSet<u64> = seeds
            .iter()
            .enumerate()
            .filter(|&(j, _)| if both_ways { j > i } else { j != i })
            .map(|(_, &other)| other)
            .collect();
        walks.push(breadth_first(&walk, &[seed], None, wanted)?);
    }
    let mut paths = Vec::new();
    for i in 0..seeds.len() {
        for j in i + 1..seeds.len() {
            let there = walks[i].distance.get(&seeds[j]);
            let back = if both_ways {
                None
            } else {
                walks[j].distance.get(&seeds[i])
            };
            let (nodes, edges) = match (there, back) {
                (Some(d), b) if b.is_none_or(|b| d <= b) => walks[i].path_to(seeds[j]),
                (_, Some(_)) => walks[j].path_to(seeds[i]),
                _ => continue,
            };
            paths.push((i, j, nodes, edges));
        }
    }
    Ok(paths)
}

/// A node's degree as GraphRAG counts it: its distinct neighbours, with a self-loop counting two
fn context_degree(graph: &Graph, node: u64) -> usize {
    let mut others: FxHashSet<u64> = FxHashSet::default();
    let mut self_loop = false;
    for &(_, other) in graph.out_pairs(node).iter().chain(graph.in_pairs(node)) {
        if other == node {
            self_loop = true;
        } else {
            others.insert(other);
        }
    }
    others.len() + if self_loop { 2 } else { 0 }
}

/// The degree of each node, as GraphRAG counts it (see `context_degree()`).
#[pyfunction]
pub fn retrieval_degrees(graph: &Graph, nodes: Vec<u64>) -> Vec<usize> {
    nodes
        .into_iter()
        .map(|node| context_degree(graph, node))
        .collect()
}

/// The edges to keep among `nodes`, as `(edge ID, source, target, score)`, best first.
///
/// `edges` gives the edges; without it, they're every edge between two of `nodes` that `rels`
/// allows. The score is the edge's `weight`, or without `weight` the sum of its ends' degrees in
/// the whole graph (GraphRAG's combined degree). Ties go by edge ID.
#[pyfunction]
#[pyo3(signature = (graph, nodes, edges=None, rels=None, weight=None))]
pub fn retrieval_edges(
    py: Python<'_>,
    graph: &Graph,
    nodes: Vec<u64>,
    edges: Option<Vec<u64>>,
    rels: Option<Vec<String>>,
    weight: Option<&str>,
) -> PyResult<Vec<(u64, u64, u64, f64)>> {
    let edge_ids = match edges {
        Some(edges) => edges,
        None => {
            let walk = Walk::new(py, graph, "all", rels)?;
            let kept: FxHashSet<u64> = nodes.iter().copied().collect();
            let mut found = Vec::new();
            // Each edge is listed once, with its stored source
            for &node in &kept {
                for &(edge, other) in graph.out_pairs(node) {
                    if kept.contains(&other) && walk.allowed(edge)? {
                        found.push(edge);
                    }
                }
            }
            found
        }
    };
    let mut degrees: FxHashMap<u64, usize> = FxHashMap::default();
    let mut degree = |node: u64| {
        *degrees
            .entry(node)
            .or_insert_with(|| context_degree(graph, node))
    };
    let mut scored = Vec::with_capacity(edge_ids.len());
    for edge_id in edge_ids {
        let edge = graph
            .edge_by_id(edge_id)
            .ok_or_else(|| PyValueError::new_err(format!("no edge {edge_id}")))?;
        let score = match weight {
            Some(name) => require_named_edge_weight(py, edge, name, "weight")?,
            None => (degree(edge.source) + degree(edge.target)) as f64,
        };
        scored.push((edge_id, edge.source, edge.target, score));
    }
    scored.sort_by(|a, b| b.3.total_cmp(&a.3).then(a.0.cmp(&b.0)));
    Ok(scored)
}

/// The graph of `nodes` and `edges`, each keeping its ID, label, weight and attributes (copied).
#[pyfunction]
pub fn retrieval_graph(
    py: Python<'_>,
    graph: &Graph,
    nodes: Vec<u64>,
    edges: Vec<u64>,
) -> PyResult<Graph> {
    let mut result = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let mut ordered = nodes;
    ordered.sort_unstable();
    ordered.dedup();
    for id in ordered {
        let node = graph
            .node_by_id(id)
            .ok_or_else(|| PyValueError::new_err(format!("no node {id}")))?;
        result.add_node_rust(Node {
            id,
            label: node.label.clone(),
            attributes: copy_attrs(py, &node.attributes),
            types: node.types,
            time: node.time.clone(),
        })?;
    }
    let wanted: FxHashSet<u64> = edges.into_iter().collect();
    for edge in graph.get_edges_internal() {
        if wanted.contains(&edge.id) {
            result.add_edge_rust(Edge {
                id: edge.id,
                source: edge.source,
                target: edge.target,
                weight: edge.weight,
                attributes: copy_attrs(py, &edge.attributes),
                types: edge.types,
                time: edge.time.clone(),
                key: edge.key.clone(),
            })?;
        }
    }
    Ok(result)
}
