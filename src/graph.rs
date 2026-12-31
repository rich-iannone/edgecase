//! Graph data structure and core operations

use crate::algorithms::sparse_eigen::{CsrMatrix, RankOneUpdate, SymmetricOperator};
use crate::edge_key::{KeySpec, KeyValue, Sameness};
use crate::temporal::{
    CycleRows, Derive, EdgeState, EdgeTime, Inclusive, JourneyHops, JourneyRows, Lifetimes,
    MotifRows, NodeKeys, NodeSpans, NodeTime, TimeConfig, TimeCounts, TimeIndex, TimeSpec,
    TimedEdges,
};
use crate::utils::Seed;
use nalgebra as na;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySet, PyString, PyTuple};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// (blocks, cohesion of each block, parent index of each block) from cohesive blocking.
type CohesiveBlocks = (Vec<Vec<u64>>, Vec<usize>, Vec<Option<usize>>);

/// A node in the graph
#[pyclass]
#[derive(Debug)]
pub struct Node {
    #[pyo3(get)]
    pub id: u64,
    #[pyo3(get, set)]
    pub label: Option<String>,
    #[pyo3(get, set)]
    pub attributes: Option<Py<PyDict>>,
    /// Which type record (of the columns of the table the attributes were read from) the
    /// attributes carry, 0 for none; `get_node_df()` and `get_edge_df()` look the records up
    pub types: u32,
    /// The node's declared lifetime, on a graph with time (see `crate::temporal`)
    pub time: Option<Box<NodeTime>>,
}

impl Node {
    /// The label, or the ID when there's no label (or an empty one), for display
    pub(crate) fn label_or_id(&self) -> String {
        match &self.label {
            Some(label) if !label.is_empty() => label.clone(),
            _ => self.id.to_string(),
        }
    }
}

/// Shallow copy of an attributes dict, so a cloned node or edge (a derived graph, or the object
/// `get_node()`/`get_edge()` returns) never shares its dict with the original
pub(crate) fn copy_attrs(py: Python, attrs: &Option<Py<PyDict>>) -> Option<Py<PyDict>> {
    attrs.as_ref().map(|d| {
        d.bind(py)
            .copy()
            .map(|c| c.unbind())
            .unwrap_or_else(|_| d.clone_ref(py))
    })
}

impl Clone for Node {
    fn clone(&self) -> Self {
        Python::with_gil(|py| Node {
            id: self.id,
            label: self.label.clone(),
            attributes: copy_attrs(py, &self.attributes),
            types: self.types,
            time: self.time.clone(),
        })
    }
}

#[pymethods]
impl Node {
    #[new]
    #[pyo3(signature = (id, label=None, attributes=None))]
    fn new(id: u64, label: Option<String>, attributes: Option<Py<PyDict>>) -> Self {
        Node {
            id,
            label,
            attributes,
            types: 0,
            time: None,
        }
    }

    fn __repr__(&self) -> String {
        if let Some(ref label) = self.label {
            format!("Node(id={}, label='{}')", self.id, label)
        } else {
            format!("Node(id={})", self.id)
        }
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/// An edge connecting two nodes
#[pyclass]
#[derive(Debug)]
pub struct Edge {
    #[pyo3(get, set)]
    pub id: u64,
    #[pyo3(get)]
    pub source: u64,
    #[pyo3(get)]
    pub target: u64,
    #[pyo3(get, set)]
    pub weight: Option<f64>,
    #[pyo3(get, set)]
    pub attributes: Option<Py<PyDict>>,
    /// Which type record (of the columns of the table the attributes were read from) the
    /// attributes carry, 0 for none; `get_node_df()` and `get_edge_df()` look the records up
    pub types: u32,
    /// The edge's time, on a graph with time (see `crate::temporal`)
    pub time: Option<Box<EdgeTime>>,
    /// The edge key of the graph holding the edge (see `crate::edge_key`)
    pub key: Option<Arc<KeySpec>>,
}

impl Clone for Edge {
    fn clone(&self) -> Self {
        Python::with_gil(|py| Edge {
            id: self.id,
            source: self.source,
            target: self.target,
            weight: self.weight,
            attributes: copy_attrs(py, &self.attributes),
            types: self.types,
            time: self.time.clone(),
            key: self.key.clone(),
        })
    }
}

/// Reject NaN edge weights: they compare false with everything, so sorting and best-choice
/// steps in the algorithms would abort or loop. Infinite weights (such as unbounded
/// capacities) are allowed.
fn check_edge_weight(weight: Option<f64>) -> PyResult<()> {
    match weight {
        Some(w) if w.is_nan() => Err(pyo3::exceptions::PyValueError::new_err(
            "Edge weight must not be NaN",
        )),
        _ => Ok(()),
    }
}

/// A value given to an edge's weight: a number (not NaN) or `None`
fn weight_value(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if let Ok(weight) = value.extract::<f64>() {
        check_edge_weight(Some(weight))?;
        Ok(Some(weight))
    } else if value.is_none() {
        Ok(None)
    } else {
        let kind = value
            .get_type()
            .name()
            .map_or("value".into(), |n| n.to_string());
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "an edge's weight must be a number or None; got {kind}"
        )))
    }
}

/// `amount` distinct numbers from `0..total`, uniformly at random and in random order, in
/// O(`amount`) memory. Up to half of `total`, it draws and rejects repeats (under two draws
/// each on average); above that, it draws the numbers to leave out and shuffles the rest.
fn sample_indices(rng: &mut impl Rng, total: usize, amount: usize) -> Vec<usize> {
    if amount <= total / 2 {
        let mut seen = FxHashSet::with_capacity_and_hasher(amount, Default::default());
        let mut picked = Vec::with_capacity(amount);
        while picked.len() < amount {
            let k = rng.gen_range(0..total);
            if seen.insert(k) {
                picked.push(k);
            }
        }
        picked
    } else {
        let left_out: FxHashSet<usize> = sample_indices(rng, total, total - amount)
            .into_iter()
            .collect();
        let mut picked: Vec<usize> = (0..total).filter(|k| !left_out.contains(k)).collect();
        picked.shuffle(rng);
        picked
    }
}

/// The `k`th of the `n(n-1)/2` node pairs `(i, j)` with `i < j`, in row order
fn undirected_pair(n: usize, k: usize) -> (usize, usize) {
    // row i holds the pairs (i, i+1) .. (i, n-1) and starts at this index
    let start = |i: usize| i * (2 * n - i - 1) / 2;
    let b = (2 * n - 1) as f64;
    let mut i = ((b - (b * b - 8.0 * k as f64).max(0.0).sqrt()) / 2.0) as usize;
    // the floating-point estimate can be off by one either way for large n
    while i > 0 && start(i) > k {
        i -= 1;
    }
    while start(i + 1) <= k {
        i += 1;
    }
    (i, i + 1 + k - start(i))
}

/// The `k`th of the `n(n-1)` ordered node pairs `(i, j)` with `i != j`, in row order
fn directed_pair(n: usize, k: usize) -> (usize, usize) {
    let (i, r) = (k / (n - 1), k % (n - 1));
    (i, if r < i { r } else { r + 1 })
}

#[pymethods]
impl Edge {
    #[new]
    #[pyo3(signature = (id, source, target, weight=None, attributes=None))]
    fn new(
        id: u64,
        source: u64,
        target: u64,
        weight: Option<f64>,
        attributes: Option<Py<PyDict>>,
    ) -> Self {
        Edge {
            id,
            source,
            target,
            weight,
            attributes,
            types: 0,
            time: None,
            key: None,
        }
    }

    fn __repr__(&self) -> String {
        format!("Edge(id={}, {} -> {})", self.id, self.source, self.target)
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/// Unit-capacity max flow on nodes `0..n`, set up once for many flows over the same graph.
/// Each edge is a pair of arcs `2k` and `2k + 1`, so `arc ^ 1` is the reverse of `arc`.
pub(crate) struct UnitFlow {
    arcs_at: Vec<Vec<usize>>,
    head: Vec<usize>,
    capacity: Vec<u32>,
    residual: Vec<u32>,
    // The arc each node was reached by, in the search that last reached it (`seen`)
    via: Vec<usize>,
    seen: Vec<usize>,
    stamp: usize,
    // Every node the last search reached, in the order it reached them
    queue: Vec<usize>,
    // The edges (`arc >> 1`) whose arcs a flow into a set changed, to reset after it
    touched: Vec<usize>,
}

impl UnitFlow {
    pub(crate) fn new(n: usize) -> Self {
        UnitFlow {
            arcs_at: vec![Vec::new(); n],
            head: Vec::new(),
            capacity: Vec::new(),
            residual: Vec::new(),
            via: vec![0; n],
            seen: vec![0; n],
            stamp: 0,
            queue: Vec::new(),
            touched: Vec::new(),
        }
    }

    /// Add an edge from `a` to `b` with capacity 1, usable both ways if `both_ways`
    pub(crate) fn add_edge(&mut self, a: usize, b: usize, both_ways: bool) {
        for (from, to, cap) in [(a, b, 1), (b, a, u32::from(both_ways))] {
            self.arcs_at[from].push(self.head.len());
            self.head.push(to);
            self.capacity.push(cap);
        }
    }

    /// The max flow into `sink` from the nodes marked in `sources` taken together, or `limit`
    /// if it is at least that. Each path is searched for backwards from `sink`, stopping at the
    /// first source reached, and afterwards only the arcs the paths used are reset, so a flow
    /// whose paths are short costs little more than they do.
    pub(crate) fn set_to_sink_up_to(
        &mut self,
        sources: &[bool],
        sink: usize,
        limit: usize,
    ) -> usize {
        if self.residual.len() != self.capacity.len() {
            self.residual.clone_from(&self.capacity);
        }
        let mut flow = 0;
        while flow < limit && self.augment_from_set(sources, sink) {
            flow += 1;
        }
        for edge in std::mem::take(&mut self.touched) {
            for arc in [2 * edge, 2 * edge + 1] {
                self.residual[arc] = self.capacity[arc];
            }
        }
        flow
    }

    /// Push one unit into `sink` from any of `sources`, along a shortest path with capacity
    /// left, if there is one
    fn augment_from_set(&mut self, sources: &[bool], sink: usize) -> bool {
        self.stamp += 1;
        self.seen[sink] = self.stamp;
        self.queue.clear();
        self.queue.push(sink);
        let mut next = 0;
        while let Some(&node) = self.queue.get(next) {
            next += 1;
            for &out in &self.arcs_at[node] {
                // `out ^ 1` is the arc into `node` from the far end of `out`
                let (arc, prev) = (out ^ 1, self.head[out]);
                if self.residual[arc] == 0 || self.seen[prev] == self.stamp {
                    continue;
                }
                self.seen[prev] = self.stamp;
                self.via[prev] = arc;
                if sources[prev] {
                    let mut at = prev;
                    while at != sink {
                        let arc = self.via[at];
                        self.residual[arc] -= 1;
                        self.residual[arc ^ 1] += 1;
                        self.touched.push(arc >> 1);
                        at = self.head[arc];
                    }
                    return true;
                }
                self.queue.push(prev);
            }
        }
        false
    }

    /// After a flow into `sink` that came out below its limit, the nodes from which `sink` can
    /// still be reached: a side of a smallest cut between the sources and `sink`, holding `sink`
    pub(crate) fn sink_side(&self) -> &[usize] {
        &self.queue
    }

    /// The nodes reachable from `from` along arcs with capacity, in breadth-first order
    pub(crate) fn order_from(&self, from: usize) -> Vec<usize> {
        let mut reached = vec![false; self.arcs_at.len()];
        reached[from] = true;
        let mut order = vec![from];
        let mut next = 0;
        while let Some(&node) = order.get(next) {
            next += 1;
            for &arc in &self.arcs_at[node] {
                let head = self.head[arc];
                if self.usable(arc) && !reached[head] {
                    reached[head] = true;
                    order.push(head);
                }
            }
        }
        order
    }

    /// Whether `arc` has capacity: both arcs of an edge added both ways, only the first arc of
    /// one added one way
    fn usable(&self, arc: usize) -> bool {
        self.capacity[arc] > 0
    }
}

/// The edge connectivity of nodes `0..n` joined by `edges` (self-loops excluded), or `limit` if
/// it is at least that, for a graph already known to be connected and bridgeless (strongly
/// connected if `directed`).
///
/// `s` is a node with the fewest edges in or out, which bounds the answer, and nodes join a
/// set of members one at a time, starting with `s`, each after a flow into it from the members
/// before it (taken together) that stops once it reaches the smallest cut found so far. The
/// first member on the far side of a smallest cut that leaves `s` on the near side gets a flow
/// no larger than the cut, and on a directed graph a second pass over the reversed arcs finds
/// the cuts the other way.
///
/// Few nodes need to be members (Matula's dominating-set method; the argument works one way at
/// a time on a directed graph). With `d` the fewest distinct neighbors any node has (the
/// fewest it has edges from, for one way), a side of a cut smaller than `d` has more than `d`
/// nodes, as `t` nodes with `d` neighbors each have at least `t * (d + 1 - t)` edges leaving
/// them. So the far side has more nodes than the cut has edges, and a node with every edge into
/// it from its own side, and with each new member a node not yet joined by an edge from one, a
/// member lands on that side. That finds any cut smaller than `d`, so it settles the answer
/// when `s` has no more than `d` edges, as in any graph without parallel edges; otherwise
/// `multigraph_edge_connectivity` (undirected) or every node a member (directed) does.
pub(crate) fn bridgeless_edge_connectivity(
    n: usize,
    edges: &[(usize, usize)],
    directed: bool,
    limit: usize,
) -> usize {
    if let Some(found) = dominated_edge_connectivity(n, edges, directed, limit) {
        return found;
    }
    let (mut nets, source, best) = member_nets(n, edges, directed, limit);
    if directed {
        return member_flows(&mut nets, source, best, 1, false);
    }
    let limit = i64::try_from(best).unwrap_or(i64::MAX);
    let found =
        crate::algorithms::connectivity_extras::multigraph_edge_connectivity(n, edges, limit);
    usize::try_from(found).unwrap_or(best)
}

/// `bridgeless_edge_connectivity` when the dominating-set search settles it, or `None`.
pub(crate) fn dominated_edge_connectivity(
    n: usize,
    edges: &[(usize, usize)],
    directed: bool,
    limit: usize,
) -> Option<usize> {
    let (mut nets, source, best) = member_nets(n, edges, directed, limit);
    // Connected and bridgeless (or strongly connected) rules out anything below this
    let floor = if directed { 1 } else { 2 };
    if best <= floor {
        return Some(best);
    }
    let ways = 1 + usize::from(directed);
    let mut fewest_neighbors = usize::MAX;
    for net in &nets[..ways] {
        let mut last_seen_from = vec![usize::MAX; n];
        for x in 0..n {
            let mut neighbors = 0;
            for &arc in net.arcs_at[x].iter().filter(|&&arc| net.usable(arc)) {
                let y = net.head[arc];
                if last_seen_from[y] != x {
                    last_seen_from[y] = x;
                    neighbors += 1;
                }
            }
            fewest_neighbors = fewest_neighbors.min(neighbors);
        }
    }
    (best <= fewest_neighbors).then(|| member_flows(&mut nets[..ways], source, best, floor, true))
}

/// The flow networks for `member_flows` (the edges, then on a directed graph the edges
/// reversed), a node `s` with the fewest edges in or out, and that number capped at `limit`.
fn member_nets(
    n: usize,
    edges: &[(usize, usize)],
    directed: bool,
    limit: usize,
) -> ([UnitFlow; 2], usize, usize) {
    let mut nets = [
        UnitFlow::new(n),
        UnitFlow::new(if directed { n } else { 0 }),
    ];
    let (mut out_edges, mut in_edges) = (vec![0; n], vec![0; n]);
    for &(a, b) in edges {
        nets[0].add_edge(a, b, !directed);
        if directed {
            nets[1].add_edge(b, a, false);
        }
        out_edges[a] += 1;
        in_edges[b] += 1;
    }
    // Removing every edge out of (or into) a node cuts it off, which bounds the answer
    let edges_at = |i: usize| {
        if directed {
            out_edges[i].min(in_edges[i])
        } else {
            out_edges[i] + in_edges[i]
        }
    };
    let source = (0..n).min_by_key(|&i| edges_at(i)).unwrap_or(0);
    let best = if n == 0 {
        0
    } else {
        edges_at(source).min(limit)
    };
    (nets, source, best)
}

/// The least of `best` and, in each of `nets`, the flows into each member from the members
/// before it (taken together), with members taken from `source` on in breadth-first order (so
/// that each is close to the ones before) and, if `dominate`, only those no member has an arc
/// into yet. Stops at `floor`.
fn member_flows(
    nets: &mut [UnitFlow],
    source: usize,
    mut best: usize,
    floor: usize,
    dominate: bool,
) -> usize {
    for net in nets {
        let n = net.arcs_at.len();
        let (mut members, mut dominated) = (vec![false; n], vec![false; n]);
        for v in net.order_from(source) {
            if dominated[v] {
                continue;
            }
            if v != source {
                best = best.min(net.set_to_sink_up_to(&members, v, best));
                if best <= floor {
                    return best;
                }
            }
            members[v] = true;
            dominated[v] = true;
            if dominate {
                for &arc in &net.arcs_at[v] {
                    if net.usable(arc) {
                        dominated[net.head[arc]] = true;
                    }
                }
            }
        }
    }
    best
}

/// Edges taken out of a graph by `_take_edges()`, to be put back by `_restore_edges()`: each
/// with its position, in increasing order, and whether it was selected, with the adjacency
/// lists of their ends as they were
#[pyclass]
pub struct KeptEdges {
    edges: Vec<(usize, Edge, bool)>,
    adjacency: Vec<(u64, Vec<u64>)>,
}

#[pymethods]
impl KeptEdges {
    fn __len__(&self) -> usize {
        self.edges.len()
    }
}

/// Nodes taken out of a graph by `_take_nodes()`, once their edges were, to be put back by
/// `_restore_nodes()`: each with whether it was selected and its adjacency list, if it had one
#[pyclass]
pub struct KeptNodes {
    nodes: Vec<(Node, bool, Option<Vec<u64>>)>,
}

#[pymethods]
impl KeptNodes {
    fn __len__(&self) -> usize {
        self.nodes.len()
    }
}

/// Main graph structure
#[pyclass]
pub struct Graph {
    // Node system
    next_node_id: u64,
    pub(crate) nodes: FxHashMap<u64, Node>,
    node_labels: FxHashMap<String, u64>,
    deleted_node_ids: FxHashSet<u64>,
    // Edge system
    pub(crate) edges: Vec<Edge>,
    next_edge_id: u64,
    deleted_edge_ids: FxHashSet<u64>,
    // Adjacency
    adjacency_list: FxHashMap<u64, Vec<u64>>,
    // Graph properties
    pub(crate) directed: bool,
    pub(crate) weighted: bool,
    // Selection state
    selected_nodes: FxHashSet<u64>,
    selected_edges: FxHashSet<u64>,
    // Creation order tracking
    node_creation_order: Vec<u64>,
    edge_creation_order: Vec<u64>,
    // Lazily built lookup tables over `edges` (see `EdgeIndex`); reset whenever edges are
    // removed or edited, and extended in place when edges are added
    edge_index: std::sync::OnceLock<EdgeIndex>,
    // Lookups by edge ID that scanned `edges` since the index was last reset (see
    // `edge_position()`)
    edge_scans: std::sync::atomic::AtomicU32,
    // What `set_time()` recorded, shared by every edge's and node's time (see
    // `crate::temporal`)
    pub(crate) time: Option<Arc<TimeConfig>>,
    // Set when a method building this graph found edges or nodes whose times couldn't be
    // read under one configuration, so the graph stays without time
    pub(crate) time_off: bool,
    // The timed edges sorted by time, built on first use; reset with `edge_index`
    pub(crate) time_index: std::sync::OnceLock<TimeIndex>,
    // What `set_edge_key()` recorded, and the edge holding each key value (see
    // `crate::edge_key`)
    pub(crate) edge_key: Option<Arc<KeySpec>>,
    pub(crate) key_index: FxHashMap<KeyValue, u64>,
    // Set when a method building this graph found two edges with one key, so the graph stays
    // without one
    pub(crate) key_off: bool,
}

/// O(1) lookups over `Graph::edges`, built on first use.
///
/// `get_edge_weight()` and `get_edge()` used to scan the whole edge list, and Dijkstra calls
/// `get_edge_weight()` on every relaxation, so all-pairs shortest paths cost O(V·E²).
struct EdgeIndex {
    /// (from, to) -> smallest weight among the edges joining them, i.e. the cost of stepping
    /// from `from` to `to`; undirected edges count in both orientations. Missing weights are
    /// 1.0. (This used to be the *first* edge's weight, so a cheaper parallel edge added later
    /// was ignored by every weighted path search.)
    weight_by_pair: FxHashMap<(u64, u64), f64>,
    /// (from, to) -> sum of the weights of all edges joining them (parallel edges add up), for
    /// tie-strength style measures; undirected edges count in both orientations
    total_weight_by_pair: FxHashMap<(u64, u64), f64>,
    /// edge ID -> position in `edges`
    position_by_id: FxHashMap<u64, usize>,
    /// (source, target) -> positions of every edge stored in exactly that orientation (used by
    /// AdaStar, which resolves each edge's weight, with an attribute fallback, before taking
    /// the minimum)
    positions_by_pair: FxHashMap<(u64, u64), Vec<usize>>,
    /// node -> distinct nodes with an edge into it (both endpoints for undirected edges)
    predecessors: FxHashMap<u64, Vec<u64>>,
    /// node -> number of edges stored with it as target (parallel edges and self-loops each
    /// count once), so a directed in-degree is O(1) instead of a scan of every edge
    in_degree: FxHashMap<u64, usize>,
    /// node -> (edge ID, target) for every edge stored with the node as its source, in edge
    /// creation order
    out_edges: FxHashMap<u64, Vec<(u64, u64)>>,
    /// node -> (edge ID, source) for every edge stored with the node as its target, in edge
    /// creation order
    in_edges: FxHashMap<u64, Vec<(u64, u64)>>,
}

impl EdgeIndex {
    fn build(edges: &[Edge], directed: bool) -> Self {
        let mut index = EdgeIndex {
            weight_by_pair: FxHashMap::with_capacity_and_hasher(
                edges.len() * 2,
                Default::default(),
            ),
            position_by_id: FxHashMap::with_capacity_and_hasher(edges.len(), Default::default()),
            total_weight_by_pair: FxHashMap::with_capacity_and_hasher(
                edges.len() * 2,
                Default::default(),
            ),
            positions_by_pair: FxHashMap::with_capacity_and_hasher(edges.len(), Default::default()),
            predecessors: FxHashMap::default(),
            in_degree: FxHashMap::default(),
            out_edges: FxHashMap::default(),
            in_edges: FxHashMap::default(),
        };
        for (position, edge) in edges.iter().enumerate() {
            index.add(edge, position, directed);
        }
        index
    }

    /// Record an edge stored at `position`
    fn add(&mut self, edge: &Edge, position: usize, directed: bool) {
        let weight = edge.weight.unwrap_or(1.0);
        let mut orientations = vec![(edge.source, edge.target)];
        if !directed && edge.source != edge.target {
            orientations.push((edge.target, edge.source));
        }
        for pair in orientations {
            self.weight_by_pair
                .entry(pair)
                .and_modify(|w| *w = w.min(weight))
                .or_insert(weight);
            *self.total_weight_by_pair.entry(pair).or_insert(0.0) += weight;
        }
        self.position_by_id.insert(edge.id, position);
        self.positions_by_pair
            .entry((edge.source, edge.target))
            .or_default()
            .push(position);
        *self.in_degree.entry(edge.target).or_insert(0) += 1;
        self.out_edges
            .entry(edge.source)
            .or_default()
            .push((edge.id, edge.target));
        self.in_edges
            .entry(edge.target)
            .or_default()
            .push((edge.id, edge.source));
        Self::add_predecessor(&mut self.predecessors, edge.target, edge.source);
        if !directed {
            Self::add_predecessor(&mut self.predecessors, edge.source, edge.target);
        }
    }

    fn add_predecessor(predecessors: &mut FxHashMap<u64, Vec<u64>>, node: u64, pred: u64) {
        let preds = predecessors.entry(node).or_default();
        if !preds.contains(&pred) {
            preds.push(pred);
        }
    }

    /// Work out the weights of the pair `source`-`target` again after one of its edges changed
    /// weight, from its edges in the order `build()` takes them, so the sums come out the same
    fn reweigh(&mut self, edges: &[Edge], source: u64, target: u64, directed: bool) {
        let mut positions = self
            .positions_by_pair
            .get(&(source, target))
            .cloned()
            .unwrap_or_default();
        let mut orientations = vec![(source, target)];
        if !directed && source != target {
            if let Some(reverse) = self.positions_by_pair.get(&(target, source)) {
                positions.extend_from_slice(reverse);
            }
            positions.sort_unstable();
            orientations.push((target, source));
        }
        let mut lowest = f64::INFINITY;
        let mut total = 0.0;
        for position in positions {
            let weight = edges[position].weight.unwrap_or(1.0);
            lowest = lowest.min(weight);
            total += weight;
        }
        for pair in orientations {
            self.weight_by_pair.insert(pair, lowest);
            self.total_weight_by_pair.insert(pair, total);
        }
    }
}

// Edge-index helpers (outside #[pymethods], so they aren't exposed to Python)
impl Graph {
    /// The edge lookup index, built from `edges` on first use
    fn edge_index(&self) -> &EdgeIndex {
        self.edge_index
            .get_or_init(|| EdgeIndex::build(&self.edges, self.directed))
    }

    /// `(edge ID, other endpoint)` for the edges stored with `node_id` as source (`out`) and/or
    /// target (`inward`), in edge creation order and each edge once (a self-loop is both)
    fn incident_pairs(&self, node_id: u64, out: bool, inward: bool) -> Vec<(u64, u64)> {
        let index = self.edge_index();
        let mut pairs = Vec::new();
        if out {
            if let Some(edges) = index.out_edges.get(&node_id) {
                pairs.extend_from_slice(edges);
            }
        }
        if inward {
            if let Some(edges) = index.in_edges.get(&node_id) {
                // with `out` too, a self-loop is already listed
                pairs.extend(
                    edges
                        .iter()
                        .filter(|&&(_, s)| !(out && s == node_id))
                        .copied(),
                );
            }
        }
        pairs
    }

    /// The positions in `edges` of the edges at node `id`, in increasing order
    pub(crate) fn incident_positions(&self, id: u64) -> Vec<usize> {
        let index = self.edge_index();
        let mut positions: Vec<usize> = self
            .incident_pairs(id, true, true)
            .iter()
            .map(|(edge, _)| index.position_by_id[edge])
            .collect();
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// `set_node_attr()` for a node that exists, where `check` is whether a new lifetime is
    /// checked against the node's edges (when violations raise)
    fn write_node_attr(
        &mut self,
        py: Python,
        node_id: u64,
        key: &str,
        value: PyObject,
        check: bool,
    ) -> PyResult<()> {
        // A new lifetime is checked before anything changes
        let time = self.node_time_for_set(py, node_id, key, value.bind(py), check)?;
        let node = self.nodes.get_mut(&node_id).expect("a node's ID");

        // Get or create attributes dict
        if node.attributes.is_none() {
            let dict = PyDict::new(py);
            node.attributes = Some(dict.unbind());
        }

        // Update the attribute
        if let Some(ref attrs) = node.attributes {
            attrs.bind(py).set_item(key, value)?;
        }
        if let Some(time) = time {
            node.time = time;
            self.after_node_write(py, node_id, key)?;
        }

        Ok(())
    }

    /// `set_edge_attr()` for the edge at `position`, its new time (when `key` holds time) and
    /// key checked
    fn write_edge_attr(
        &mut self,
        py: Python,
        position: usize,
        key: &str,
        value: PyObject,
        time: Option<Option<Box<EdgeTime>>>,
    ) -> PyResult<()> {
        let edge = &mut self.edges[position];

        // Special handling for weight
        if key == "weight" {
            let weight = weight_value(value.bind(py))?;
            if edge.weight != weight {
                edge.weight = weight;
                let (source, target) = (edge.source, edge.target);
                // The index stays, with the weights of the edge's pair worked out again
                if let Some(index) = self.edge_index.get_mut() {
                    index.reweigh(&self.edges, source, target, self.directed);
                }
            }
        } else {
            // Handle regular attributes
            if edge.attributes.is_none() {
                let dict = PyDict::new(py);
                edge.attributes = Some(dict.unbind());
            }

            if let Some(ref attrs) = edge.attributes {
                attrs.bind(py).set_item(key, value)?;
            }
            if let Some(time) = time {
                edge.time = time;
                self.time_index.take();
            }
        }
        Ok(())
    }

    /// `_update_edges()`
    fn update_edges<'py>(
        &mut self,
        py: Python<'py>,
        edits: Vec<(u64, Bound<'py, PyDict>)>,
    ) -> PyResult<()> {
        let index = self.edge_index();
        let positions = edits
            .iter()
            .map(|(id, _)| {
                index.position_by_id.get(id).copied().ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!(
                        "Edge with ID {} does not exist",
                        id
                    ))
                })
            })
            .collect::<PyResult<Vec<usize>>>()?;
        let mut merged = Vec::with_capacity(edits.len());
        let mut weights = Vec::with_capacity(edits.len());
        let mut changed = Vec::with_capacity(edits.len());
        for ((_, changes), &position) in edits.iter().zip(&positions) {
            let attrs = match &self.edges[position].attributes {
                Some(attrs) => attrs.bind(py).copy()?,
                None => PyDict::new(py),
            };
            let (mut weight, mut names) = (None, Vec::new());
            for (name, value) in changes.iter() {
                let name: String = name.extract()?;
                if name == "weight" {
                    weight = Some(weight_value(&value)?);
                } else {
                    attrs.set_item(&name, value)?;
                    names.push(name);
                }
            }
            merged.push(attrs);
            weights.push(weight);
            changed.push(names);
        }
        let rekey = self.keys_for_edits(py, &positions, &merged, &changed)?;
        self.check_edge_edits(py, &positions, &merged, &changed)?;
        // Under edge_time_from=, a time attribute can only be given the value it has
        let retime = self.time.clone().filter(|c| c.derive.is_none());
        let edits = positions.into_iter().zip(merged).zip(weights).zip(changed);
        for (((position, attrs), weight), names) in edits {
            let edge = &mut self.edges[position];
            if !names.is_empty() {
                edge.attributes = Some(attrs.clone().unbind());
            }
            if let Some(weight) = weight.filter(|&w| w != edge.weight) {
                edge.weight = weight;
                let (source, target) = (edge.source, edge.target);
                if let Some(index) = self.edge_index.get_mut() {
                    index.reweigh(&self.edges, source, target, self.directed);
                }
            }
            if retime
                .as_ref()
                .is_some_and(|c| names.iter().any(|n| c.is_edge_attr(n)))
            {
                let id = self.edges[position].id;
                let time = self.edge_time(py, id, Some(&attrs), None, None, None)?;
                self.edges[position].time = time;
                self.time_index.take();
            }
        }
        self.rekey(rekey);
        Ok(())
    }

    /// `_update_nodes()`
    fn update_nodes<'py>(
        &mut self,
        py: Python<'py>,
        edits: Vec<(u64, Bound<'py, PyDict>)>,
    ) -> PyResult<()> {
        if let Some((id, _)) = edits.iter().find(|(id, _)| !self.nodes.contains_key(id)) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node '{}' does not exist",
                id
            )));
        }
        let mut ids = Vec::with_capacity(edits.len());
        let mut merged = Vec::with_capacity(edits.len());
        let mut changed = Vec::with_capacity(edits.len());
        for (id, changes) in &edits {
            let attrs = match &self.nodes[id].attributes {
                Some(attrs) => attrs.bind(py).copy()?,
                None => PyDict::new(py),
            };
            let mut names = Vec::new();
            for (name, value) in changes.iter() {
                let name: String = name.extract()?;
                attrs.set_item(&name, value)?;
                names.push(name);
            }
            ids.push(*id);
            merged.push(attrs);
            changed.push(names);
        }
        // Checked as a whole, since under edge_time_from= a lifetime can depend on another
        self.check_node_edits(py, &ids, &merged, &changed)?;
        for ((id, attrs), names) in ids.into_iter().zip(merged).zip(changed) {
            if names.is_empty() {
                continue;
            }
            let node = self.nodes.get_mut(&id).expect("a node's ID");
            node.attributes = Some(attrs.clone().unbind());
            let timed = self
                .time
                .as_ref()
                .is_some_and(|c| names.iter().any(|n| c.is_node_attr(n)));
            if timed {
                let mut time = self.node_time(py, id, Some(&attrs), None, None, false)?;
                // The node keeps the gaps still inside its lifetime (converted, as its old
                // time was, if the times became floats)
                let node = self.nodes.get_mut(&id).expect("a node's ID");
                if let (Some(time), Some(old)) = (&mut time, &node.time) {
                    time.gaps = crate::temporal::clip_gaps(&old.gaps, time.start, time.end);
                }
                node.time = time;
                for name in &names {
                    self.after_node_write(py, id, name)?;
                }
            }
        }
        Ok(())
    }

    /// `(edge ID, target)` for the edges stored with `node_id` as source, in edge creation order
    pub(crate) fn out_pairs(&self, node_id: u64) -> &[(u64, u64)] {
        self.edge_index()
            .out_edges
            .get(&node_id)
            .map_or(&[], |edges| edges.as_slice())
    }

    /// `(edge ID, source)` for the edges stored with `node_id` as target, in edge creation order
    pub(crate) fn in_pairs(&self, node_id: u64) -> &[(u64, u64)] {
        self.edge_index()
            .in_edges
            .get(&node_id)
            .map_or(&[], |edges| edges.as_slice())
    }

    /// The ID of a node given as an int ID or a label, or `None` if it isn't one: a bool,
    /// another type, or an ID or label not in the graph
    fn resolve_node(&self, node: &Bound<'_, PyAny>) -> Option<u64> {
        use pyo3::types::{PyBool, PyInt, PyString};
        if node.is_instance_of::<PyBool>() {
            None
        } else if node.is_instance_of::<PyInt>() {
            let id: u64 = node.extract().ok()?;
            self.nodes.contains_key(&id).then_some(id)
        } else if let Ok(label) = node.downcast::<PyString>() {
            self.node_labels.get(label.to_str().ok()?).copied()
        } else {
            None
        }
    }

    /// The node with this ID
    pub(crate) fn node_by_id(&self, node_id: u64) -> Option<&Node> {
        self.nodes.get(&node_id)
    }

    /// The edge with this ID
    pub(crate) fn edge_by_id(&self, edge_id: u64) -> Option<&Edge> {
        self.edge_index()
            .position_by_id
            .get(&edge_id)
            .map(|&position| &self.edges[position])
    }

    /// `edge_by_id()` of each ID, in order. Without a built index, one scan finds them all
    /// (building the index would cost more)
    pub(crate) fn edges_by_ids(&self, edge_ids: &[u64]) -> Vec<Option<&Edge>> {
        if self.edge_index.get().is_some() {
            return edge_ids.iter().map(|&id| self.edge_by_id(id)).collect();
        }
        let largest = self.edges.iter().map(|edge| edge.id).max().unwrap_or(0);
        if largest <= 2 * self.edges.len() as u64 + 64 {
            // IDs are dense enough to index a table of positions directly
            let mut position = vec![u32::MAX; largest as usize + 1];
            for (k, edge) in self.edges.iter().enumerate() {
                position[edge.id as usize] = k as u32;
            }
            return edge_ids
                .iter()
                .map(|&id| match position.get(id as usize) {
                    Some(&k) if k != u32::MAX => Some(&self.edges[k as usize]),
                    _ => None,
                })
                .collect();
        }
        let wanted: FxHashSet<u64> = edge_ids.iter().copied().collect();
        let found: FxHashMap<u64, &Edge> = self
            .edges
            .iter()
            .filter(|edge| wanted.contains(&edge.id))
            .map(|edge| (edge.id, edge))
            .collect();
        edge_ids.iter().map(|id| found.get(id).copied()).collect()
    }

    /// One more than the largest node or edge ID that may be in use (the next ID to give out)
    pub(crate) fn id_bound(&self, nodes: bool) -> u64 {
        if nodes {
            self.next_node_id
        } else {
            self.next_edge_id
        }
    }

    /// The number of nodes or edges
    pub(crate) fn element_count(&self, nodes: bool) -> usize {
        if nodes {
            self.nodes.len()
        } else {
            self.edges.len()
        }
    }

    /// Every node ID, in increasing order
    pub(crate) fn sorted_node_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// The attributes of every node or edge, in no particular order, each with whether it has
    /// a label (a node) or a weight (an edge)
    pub(crate) fn element_attributes(
        &self,
        nodes: bool,
    ) -> Box<dyn Iterator<Item = (Option<&Py<PyDict>>, bool)> + '_> {
        if nodes {
            Box::new(
                self.nodes
                    .values()
                    .map(|node| (node.attributes.as_ref(), node.label.is_some())),
            )
        } else {
            Box::new(
                self.edges
                    .iter()
                    .map(|edge| (edge.attributes.as_ref(), edge.weight.is_some())),
            )
        }
    }

    /// The IDs of the edges that `incident_pairs()` lists
    fn incident_edge_ids(&self, node_id: u64, out: bool, inward: bool) -> Vec<u64> {
        self.incident_pairs(node_id, out, inward)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Replace the edge selection with the nodes at the selected edges' targets (`heads`) or
    /// sources; an undirected edge has no direction, so both of its ends count. The edges are
    /// found through the edge index if it's built, and otherwise by one scan, which costs less
    /// than building it
    fn select_edge_ends(&mut self, heads: bool) {
        if self.selected_edges.is_empty() {
            return; // No selection, nothing to do
        }
        let mut ends =
            FxHashSet::with_capacity_and_hasher(self.selected_edges.len(), Default::default());
        let mut add = |edge: &Edge| {
            if heads || !self.directed {
                ends.insert(edge.target);
            }
            if !heads || !self.directed {
                ends.insert(edge.source);
            }
        };
        match self.edge_index.get() {
            Some(index) => {
                for id in &self.selected_edges {
                    if let Some(&position) = index.position_by_id.get(id) {
                        add(&self.edges[position]);
                    }
                }
            }
            None => {
                for edge in &self.edges {
                    if self.selected_edges.contains(&edge.id) {
                        add(edge);
                    }
                }
            }
        }
        self.selected_edges.clear();
        self.selected_nodes = ends;
    }

    /// The position of an edge in `edges`, from the edge index if it's built and by a scan if
    /// not: building the index costs far more than one scan, and a lookup between two deletions
    /// (as in a loop deleting edges by ID) would only build it to throw it away again. Once a
    /// few lookups in a row have scanned with no edit between them, though, the index is built,
    /// so a loop of lookups (one per edge, say) stays linear rather than quadratic.
    pub(crate) fn edge_position(&self, edge_id: u64) -> Option<usize> {
        const SCANS_BEFORE_INDEXING: u32 = 8;
        if self.edge_index.get().is_none() {
            let scans = self
                .edge_scans
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if scans < SCANS_BEFORE_INDEXING {
                return self.edges.iter().position(|e| e.id == edge_id);
            }
        }
        self.edge_index().position_by_id.get(&edge_id).copied()
    }

    /// Drop the edge lookup index after edges are removed or edited
    fn invalidate_edge_index(&mut self) {
        self.edge_index.take();
        self.time_index.take();
        *self.edge_scans.get_mut() = 0;
    }

    /// Remove the edges with these IDs in one pass, O(m) however many there are. Each edge
    /// takes out the first of its entries in the adjacency lists, as removing it alone would,
    /// so the neighbors left keep their order; an undirected self-loop has two entries in its
    /// node's list, and takes out both.
    fn remove_edges_by_ids(&mut self, ids: &FxHashSet<u64>) {
        if ids.is_empty() {
            return;
        }
        let pairs: Vec<(u64, u64)> = self
            .edges
            .iter()
            .filter(|e| ids.contains(&e.id))
            .map(|e| (e.source, e.target))
            .collect();
        self.drop_adjacency(&pairs);
        self.edges.retain(|e| !ids.contains(&e.id));
        self.selected_edges.retain(|id| !ids.contains(id));
        self.invalidate_edge_index();
    }

    /// Take out the adjacency entries of edges with the ends `pairs`, each the first of its
    /// entries, as `remove_edges_by_ids()` does
    fn drop_adjacency(&mut self, pairs: &[(u64, u64)]) {
        let mut entries: FxHashMap<u64, FxHashMap<u64, usize>> = FxHashMap::default();
        for &(source, target) in pairs {
            *entries
                .entry(source)
                .or_default()
                .entry(target)
                .or_default() += 1;
            if !self.directed {
                *entries
                    .entry(target)
                    .or_default()
                    .entry(source)
                    .or_default() += 1;
            }
        }
        for (node, mut counts) in entries {
            if let Some(neighbors) = self.adjacency_list.get_mut(&node) {
                neighbors.retain(|n| match counts.get_mut(n) {
                    Some(left) if *left > 0 => {
                        *left -= 1;
                        false
                    }
                    _ => true,
                });
            }
        }
    }

    /// `_take_edges()`
    fn take_edges(&mut self, ids: &FxHashSet<u64>) -> KeptEdges {
        let mut ends: Vec<u64> = Vec::new();
        let mut pairs = Vec::new();
        for edge in self.edges.iter().filter(|e| ids.contains(&e.id)) {
            ends.extend([edge.source, edge.target]);
            pairs.push((edge.source, edge.target));
        }
        ends.sort_unstable();
        ends.dedup();
        let adjacency = ends
            .into_iter()
            .filter_map(|n| self.adjacency_list.get(&n).map(|list| (n, list.clone())))
            .collect();
        self.drop_adjacency(&pairs);
        // Moved out, rather than copied, with the positions they had
        let mut taken = Vec::with_capacity(pairs.len());
        let mut left = Vec::with_capacity(self.edges.len() - pairs.len());
        for (position, edge) in std::mem::take(&mut self.edges).into_iter().enumerate() {
            if ids.contains(&edge.id) {
                let selected = self.selected_edges.remove(&edge.id);
                self.deleted_edge_ids.insert(edge.id);
                taken.push((position, edge, selected));
            } else {
                left.push(edge);
            }
        }
        self.edges = left;
        self.invalidate_edge_index();
        KeptEdges {
            edges: taken,
            adjacency,
        }
    }

    /// `_restore_edges()`
    fn restore_edges(&mut self, py: Python<'_>, kept: &mut KeptEdges) -> PyResult<()> {
        let back = std::mem::take(&mut kept.edges);
        let mut rest = std::mem::take(&mut self.edges).into_iter();
        let mut edges = Vec::with_capacity(rest.len() + back.len());
        let mut restored = Vec::with_capacity(back.len());
        for (position, mut edge, selected) in back {
            while edges.len() < position {
                edges.extend(rest.next());
            }
            // Times read under a configuration the graph no longer has are read again
            if let Some(config) = self.time.clone() {
                let stale = edge
                    .time
                    .as_ref()
                    .is_none_or(|t| !Arc::ptr_eq(&t.config, &config));
                if stale {
                    let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
                    edge.time = self.edge_time(py, edge.id, attrs.as_ref(), None, None, None)?;
                }
            }
            if selected {
                self.selected_edges.insert(edge.id);
            }
            self.deleted_edge_ids.remove(&edge.id);
            self.key_edge(&mut edge);
            restored.push(edges.len());
            edges.push(edge);
        }
        edges.extend(rest);
        self.edges = edges;
        for (node, list) in std::mem::take(&mut kept.adjacency) {
            self.adjacency_list.insert(node, list);
        }
        self.invalidate_edge_index();
        Ok(())
    }

    /// `_take_nodes()`
    fn take_nodes(&mut self, ids: &[u64]) -> PyResult<KeptNodes> {
        let taking: FxHashSet<u64> = ids.iter().copied().collect();
        if let Some(edge) = self
            .edges
            .iter()
            .find(|e| taking.contains(&e.source) || taking.contains(&e.target))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "edge {} still joins nodes being taken",
                edge.id
            )));
        }
        let mut nodes = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(node) = self.nodes.remove(id) else {
                continue;
            };
            if let Some(label) = &node.label {
                if self.node_labels.get(label) == Some(id) {
                    self.node_labels.remove(label);
                }
            }
            let selected = self.selected_nodes.remove(id);
            let adjacency = self.adjacency_list.remove(id);
            self.deleted_node_ids.insert(*id);
            nodes.push((node, selected, adjacency));
        }
        Ok(KeptNodes { nodes })
    }

    /// `_restore_nodes()`
    fn restore_nodes(&mut self, kept: &mut KeptNodes) {
        for (node, selected, adjacency) in std::mem::take(&mut kept.nodes) {
            let id = node.id;
            if let Some(label) = &node.label {
                self.node_labels.entry(label.clone()).or_insert(id);
            }
            if selected {
                self.selected_nodes.insert(id);
            }
            if let Some(list) = adjacency {
                self.adjacency_list.insert(id, list);
            }
            self.deleted_node_ids.remove(&id);
            self.nodes.insert(id, node);
        }
    }

    /// `_restore_attrs()`
    #[allow(clippy::type_complexity)]
    fn restore_attrs(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u64, Option<Bound<'_, PyDict>>, Option<f64>)>,
        nodes: Vec<(u64, Option<Bound<'_, PyDict>>, Vec<(i64, i64)>)>,
    ) -> PyResult<()> {
        let mut positions = Vec::with_capacity(edges.len());
        for (id, _, _) in &edges {
            positions.push(self.edge_position(*id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("Edge with ID {id} does not exist"))
            })?);
        }
        let attrs: Vec<Option<Bound<'_, PyDict>>> = edges.iter().map(|e| e.1.clone()).collect();
        let rekey = self.keys_for_restore(py, &positions, &attrs)?;
        let retime = self.time.clone().filter(|c| c.derive.is_none());
        for (position, (id, attrs, weight)) in positions.into_iter().zip(edges) {
            let edge = &mut self.edges[position];
            edge.attributes = attrs.as_ref().map(|a| a.clone().unbind());
            edge.weight = weight;
            if retime.is_some() {
                let time = self.edge_time(py, id, attrs.as_ref(), None, None, None)?;
                self.edges[position].time = time;
            }
        }
        self.rekey(rekey);
        for (id, attrs, gaps) in nodes {
            let Some(node) = self.nodes.get_mut(&id) else {
                continue;
            };
            node.attributes = attrs.as_ref().map(|a| a.clone().unbind());
            if self.time.is_some() {
                let mut time = self.node_time(py, id, attrs.as_ref(), None, None, false)?;
                if let Some(time) = &mut time {
                    time.gaps = gaps;
                }
                self.nodes.get_mut(&id).expect("a node's ID").time = time;
            }
        }
        self.invalidate_edge_index();
        Ok(())
    }

    /// Append an edge, keeping an already-built index up to date, and the key index
    fn push_edge(&mut self, mut edge: Edge) {
        self.key_edge(&mut edge);
        let position = self.edges.len();
        let directed = self.directed;
        if let Some(index) = self.edge_index.get_mut() {
            index.add(&edge, position, directed);
        }
        if let Some(index) = self.time_index.get_mut() {
            if !index.push(&edge, position) {
                self.time_index.take();
            }
        }
        self.edges.push(edge);
    }

    /// Store a node that has been checked (its label and ID are free), giving it the next ID if
    /// its ID is 0, and its time on a graph with time, and return its ID
    fn insert_node(&mut self, mut node: Node) -> PyResult<u64> {
        if node.id == 0 {
            node.id = self.next_node_id;
        }
        self.time_node(&mut node)?;
        Ok(self.store_node(node))
    }

    /// Store a node as `insert_node()` does, with its ID and time already given
    fn store_node(&mut self, node: Node) -> u64 {
        let node_id = node.id;
        self.next_node_id = self.next_node_id.max(node_id + 1);
        if let Some(ref label) = node.label {
            self.node_labels.insert(label.clone(), node_id);
        }
        self.node_creation_order.push(node_id);
        self.nodes.insert(node_id, node);
        self.adjacency_list.entry(node_id).or_default();
        node_id
    }

    /// Store an edge that has been checked (both ends exist, its weight isn't NaN), giving it
    /// the next ID if its ID is 0, and its time on a graph with time, and return its ID.
    /// Parallel edges are allowed.
    fn insert_edge(&mut self, mut edge: Edge) -> PyResult<u64> {
        if edge.id == 0 {
            edge.id = self.next_edge_id;
        }
        self.time_edge(&mut edge)?;
        // An edge that carries a key comes from a graph, by way of a method that builds one,
        // and a clash leaves the new graph without a key (see `key_edge()`) rather than raise
        if edge.key.is_none() {
            self.check_new_keys(std::slice::from_ref(&edge))?;
        }
        Ok(self.store_edge(edge))
    }

    /// Store an edge without weight or attributes (which can't hold a time), as
    /// `insert_edge()` does, and return its ID
    fn insert_plain_edge(&mut self, source: u64, target: u64) -> u64 {
        let mut edge = Edge::new(self.next_edge_id, source, target, None, None);
        edge.time = self.untimed_edge();
        self.store_edge(edge)
    }

    /// Store an edge as `insert_edge()` does, with its ID and time already given
    fn store_edge(&mut self, edge: Edge) -> u64 {
        let edge_id = edge.id;
        self.next_edge_id = self.next_edge_id.max(edge_id + 1);
        self.adjacency_list
            .entry(edge.source)
            .or_default()
            .push(edge.target);
        if !self.directed {
            self.adjacency_list
                .entry(edge.target)
                .or_default()
                .push(edge.source);
        }
        self.edge_creation_order.push(edge_id);
        self.push_edge(edge);
        edge_id
    }

    /// Store checked edges (both ends of each exist), as `insert_edge()` does one at a time, with
    /// the next IDs and the next of `attributes` for each. When the ends span a compact range of
    /// IDs, the new neighbors are gathered per node first so that each node's adjacency list is
    /// looked up and extended once rather than once per edge.
    fn insert_edges(
        &mut self,
        ends: &[(u64, u64)],
        mut attributes: impl Iterator<Item = Option<Py<PyDict>>>,
    ) -> PyResult<()> {
        // On a graph with time or an edge key, the edges are made, given their times and
        // checked first
        let mut timed = None;
        if self.time.is_some() || self.edge_key.is_some() {
            let mut edges: Vec<Edge> = ends
                .iter()
                .zip(self.next_edge_id..)
                .map(|(&(source, target), id)| {
                    Edge::new(id, source, target, None, attributes.next().flatten())
                })
                .collect();
            self.time_edges(&mut edges)?;
            self.check_new_keys(&edges)?;
            timed = Some(edges.into_iter());
        }
        let mut next_edge = |id: u64, (source, target): (u64, u64)| match &mut timed {
            Some(edges) => edges.next().expect("an edge for each pair"),
            None => Edge::new(id, source, target, None, attributes.next().flatten()),
        };
        let (low, high) = ends.iter().fold((u64::MAX, 0), |(low, high), &(s, t)| {
            (low.min(s).min(t), high.max(s).max(t))
        });
        let span = (high.saturating_sub(low) as usize).saturating_add(1);
        if ends.len() < 64 || span > 2 * ends.len() + 64 {
            for &pair in ends {
                let edge = next_edge(self.next_edge_id, pair);
                self.store_edge(edge);
            }
            return Ok(());
        }
        // Neighbor lists of the nodes in `low..=high`, laid end to end in edge order
        let slot = |id: u64| (id - low) as usize;
        let mut offsets = vec![0usize; span + 1];
        for &(source, target) in ends {
            offsets[slot(source) + 1] += 1;
            if !self.directed {
                offsets[slot(target) + 1] += 1;
            }
        }
        for k in 0..span {
            offsets[k + 1] += offsets[k];
        }
        let mut fill = offsets.clone();
        let mut neighbors = vec![0u64; offsets[span]];
        for &(source, target) in ends {
            neighbors[fill[slot(source)]] = target;
            fill[slot(source)] += 1;
            if !self.directed {
                neighbors[fill[slot(target)]] = source;
                fill[slot(target)] += 1;
            }
        }
        for k in 0..span {
            if offsets[k] < offsets[k + 1] {
                self.adjacency_list
                    .entry(low + k as u64)
                    .or_default()
                    .extend_from_slice(&neighbors[offsets[k]..offsets[k + 1]]);
            }
        }
        self.edges.reserve(ends.len());
        self.edge_creation_order.reserve(ends.len());
        for &pair in ends {
            let edge = next_edge(self.next_edge_id, pair);
            self.next_edge_id += 1;
            self.edge_creation_order.push(edge.id);
            self.push_edge(edge);
        }
        Ok(())
    }

    /// The nodes of `groups` (node IDs or labels) in the order listed, with the nonempty
    /// groups numbered 0, 1, ...; or `None` if a node doesn't resolve (see
    /// `resolve_node_ids()`) or is listed twice. With `labelled`, each node given by a label
    /// keeps it, for `listed_by_label()`.
    pub(crate) fn list_groups<'py>(
        &self,
        groups: &[Bound<'py, PyAny>],
        labelled: bool,
    ) -> PyResult<Option<ListedGroups<'py>>> {
        let slots = NodeSlots::new(self);
        let mut at = vec![usize::MAX; slots.len];
        let mut nodes: Vec<(u64, usize, Option<Bound<'py, PyAny>>)> = Vec::new();
        let mut code = 0usize;
        for group in groups {
            let mut empty = true;
            for node in group.try_iter()? {
                let node = node?;
                let Some(id) = self.resolve_node(&node) else {
                    return Ok(None);
                };
                let slot = slots.slot(id);
                if at[slot] != usize::MAX {
                    return Ok(None);
                }
                at[slot] = nodes.len();
                empty = false;
                // A string resolves only as a label, so it is this node's label
                let label = (labelled
                    && node
                        .downcast_exact::<PyString>()
                        .is_ok_and(|s| s.to_str().is_ok_and(|text| !text.is_empty())))
                .then_some(node);
                nodes.push((id, code, label));
            }
            if !empty {
                code += 1;
            }
        }
        Ok(Some(ListedGroups {
            slots,
            at,
            nodes,
            groups: code,
        }))
    }

    /// The partition `list_groups()` found as `by_label_or_id()` gives it, its keys the given
    /// label strings where there are some
    pub(crate) fn listed_by_label<'py>(
        &self,
        py: Python<'py>,
        listed: &ListedGroups<'py>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Slots run in node ID order
        let by_label = PyDict::new(py);
        for &at in &listed.at {
            let Some((id, code, label)) = listed.nodes.get(at) else {
                continue;
            };
            match label {
                Some(label) => by_label.set_item(label, code)?,
                None => match self.nodes.get(id).and_then(|node| node.label.as_deref()) {
                    Some(label) if !label.is_empty() => by_label.set_item(label, code)?,
                    _ => by_label.set_item(id.to_string(), code)?,
                },
            }
        }
        Ok(by_label)
    }
}

/// A partition as `Graph::list_groups()` reads it
pub(crate) struct ListedGroups<'py> {
    pub slots: NodeSlots,
    /// For each slot, the node's position in `nodes` (`usize::MAX` if not listed)
    pub at: Vec<usize>,
    /// Each node as listed: its ID, its group, and its label if given as one
    pub nodes: Vec<(u64, usize, Option<Bound<'py, PyAny>>)>,
    /// The number of nonempty groups
    pub groups: usize,
}

/// Slots for per-node tables, so a pass over the edges can count into a `Vec` instead of a hash
/// map. With compact node IDs (the usual case) a node's slot is its ID; otherwise it's the
/// node's rank among the sorted IDs.
pub(crate) struct NodeSlots {
    /// The length a per-node table needs
    pub len: usize,
    /// The sorted IDs and ID -> slot, only when the IDs are too sparse to index a table by ID
    sparse: Option<(Vec<u64>, FxHashMap<u64, usize>)>,
}

impl NodeSlots {
    pub(crate) fn new(graph: &Graph) -> Self {
        let bound = graph.next_node_id as usize;
        if bound <= 2 * graph.nodes.len() + 64 {
            Self {
                len: bound,
                sparse: None,
            }
        } else {
            let ids = graph.sorted_node_ids();
            let slots = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
            Self {
                len: ids.len(),
                sparse: Some((ids, slots)),
            }
        }
    }

    /// The slot of a node in the graph
    #[inline]
    pub(crate) fn slot(&self, id: u64) -> usize {
        match &self.sparse {
            None => id as usize,
            Some((_, slots)) => slots[&id],
        }
    }

    /// The slot of `id`, or `None` if it can't be a node of the graph (in a table indexed by
    /// ID, the slot of an ID that isn't a node's is simply never used)
    #[inline]
    pub(crate) fn get(&self, id: u64) -> Option<usize> {
        match &self.sparse {
            None => ((id as usize) < self.len).then_some(id as usize),
            Some((_, slots)) => slots.get(&id).copied(),
        }
    }

    /// Every node ID of `graph` (the graph these slots are for), in increasing order
    pub(crate) fn sorted_ids(&self, graph: &Graph) -> Vec<u64> {
        match &self.sparse {
            None => {
                let mut present = vec![false; self.len];
                for &id in graph.nodes.keys() {
                    present[id as usize] = true;
                }
                (0..self.len as u64)
                    .filter(|&id| present[id as usize])
                    .collect()
            }
            Some((ids, _)) => ids.clone(),
        }
    }
}

// SAFETY: Graph uses Send + Sync types (FxHashMap, Vec, primitives, OnceLock)
// and has no interior mutability beyond the thread-safe OnceLock cache
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

#[pymethods]
impl Graph {
    #[new]
    #[pyo3(signature = (directed=false, weighted=false))]
    fn new(directed: bool, weighted: bool) -> Self {
        Graph {
            next_node_id: 1,
            nodes: FxHashMap::default(),
            node_labels: FxHashMap::default(),
            deleted_node_ids: FxHashSet::default(),
            edges: Vec::new(),
            next_edge_id: 1,
            deleted_edge_ids: FxHashSet::default(),
            adjacency_list: FxHashMap::default(),
            directed,
            weighted,
            selected_nodes: FxHashSet::default(),
            selected_edges: FxHashSet::default(),
            node_creation_order: Vec::new(),
            edge_creation_order: Vec::new(),
            edge_index: std::sync::OnceLock::new(),
            edge_scans: std::sync::atomic::AtomicU32::new(0),
            time: None,
            time_off: false,
            time_index: std::sync::OnceLock::new(),
            edge_key: None,
            key_index: FxHashMap::default(),
            key_off: false,
        }
    }

    /// Build a graph in one call from parallel arrays of edge endpoints.
    ///
    /// This is the bulk constructor for converters (such as the NetworkX backend): one call
    /// instead of one `add_node()`/`add_edge()` call per element. The nodes are unlabeled and get
    /// the IDs `1..=num_nodes`; entry `i` is an edge from `sources[i]` to `targets[i]` with
    /// weight `weights[i]` (`None` for no weight), and edges get the IDs `1, 2, ...` in the order
    /// they are kept. Each node's neighbors (`neighbors()`) are listed in entry order. With
    /// `require_weights=True` a `None` weight is an error.
    ///
    /// With `symmetric=True` (undirected graphs only) the arrays list every edge in both
    /// orientations, the way an adjacency structure does (a self-loop once): only the entries
    /// with `source <= target` become edges, but every entry adds its target to its source's
    /// neighbors, so each node keeps the neighbor order of the adjacency structure. The listing
    /// must really be symmetric (only unequal numbers of `source < target` and `source >
    /// target` entries are detected); otherwise edges and neighbor lists disagree.
    #[staticmethod]
    #[pyo3(signature = (num_nodes, sources, targets, weights=None, directed=false, symmetric=false,
                        require_weights=false))]
    fn from_edge_arrays(
        num_nodes: u64,
        sources: Vec<u64>,
        targets: Vec<u64>,
        weights: Option<Vec<Option<f64>>>,
        directed: bool,
        symmetric: bool,
        require_weights: bool,
    ) -> PyResult<Self> {
        use pyo3::exceptions::{PyMemoryError, PyValueError};

        if sources.len() != targets.len() {
            return Err(PyValueError::new_err(
                "sources and targets must have the same length",
            ));
        }
        if let Some(ref weights) = weights {
            if weights.len() != sources.len() {
                return Err(PyValueError::new_err(
                    "weights must have the same length as sources",
                ));
            }
            for &weight in weights {
                if require_weights && weight.is_none() {
                    return Err(PyValueError::new_err("Edge weight must not be None"));
                }
                check_edge_weight(weight)?;
            }
        }
        if directed && symmetric {
            return Err(PyValueError::new_err(
                "symmetric=True is only valid for undirected graphs",
            ));
        }
        // Every node is allocated up front, so refuse absurd counts before allocating
        if num_nodes > u32::MAX as u64 {
            return Err(PyValueError::new_err(format!(
                "num_nodes must be at most {}, got {}",
                u32::MAX,
                num_nodes
            )));
        }
        if let Some((&source, &target)) = sources
            .iter()
            .zip(targets.iter())
            .find(|(&s, &t)| s == 0 || s > num_nodes || t == 0 || t > num_nodes)
        {
            return Err(PyValueError::new_err(format!(
                "Edge ({}, {}) refers to a node outside 1..={}",
                source, target, num_nodes
            )));
        }
        // A cheap check that a symmetric listing has both orientations of each edge (it does
        // not catch every mismatch: the input must really be symmetric)
        if symmetric {
            let forward = sources.iter().zip(&targets).filter(|(s, t)| s < t).count();
            let backward = sources.iter().zip(&targets).filter(|(s, t)| s > t).count();
            if forward != backward {
                return Err(PyValueError::new_err(
                    "symmetric=True needs every edge listed in both orientations",
                ));
            }
        }

        let n = num_nodes as usize;
        let capacity = if symmetric {
            sources.len() / 2 + 1
        } else {
            sources.len()
        };
        let mut graph = Graph::new(directed, weights.is_some());
        let out_of_memory = |_| PyMemoryError::new_err("not enough memory for the graph");
        graph.nodes.try_reserve(n).map_err(out_of_memory)?;
        graph.adjacency_list.try_reserve(n).map_err(out_of_memory)?;
        graph
            .node_creation_order
            .try_reserve(n)
            .map_err(out_of_memory)?;
        graph.edges.try_reserve(capacity).map_err(out_of_memory)?;
        graph
            .edge_creation_order
            .try_reserve(capacity)
            .map_err(out_of_memory)?;

        // Neighbor lists, indexed by node ID
        let mut adjacency: Vec<Vec<u64>> = Vec::new();
        adjacency.try_reserve_exact(n + 1).map_err(out_of_memory)?;
        adjacency.resize_with(n + 1, Vec::new);
        let mut edge_id = 1;
        for (i, (&source, &target)) in sources.iter().zip(targets.iter()).enumerate() {
            adjacency[source as usize].push(target);
            if symmetric {
                // The other orientation is its own entry; an undirected self-loop is listed
                // twice among a node's neighbors, as `add_edge()` lists it
                if source == target {
                    adjacency[source as usize].push(source);
                }
                if source > target {
                    continue;
                }
            } else if !directed {
                adjacency[target as usize].push(source);
            }
            let weight = weights.as_ref().and_then(|w| w[i]);
            graph.edges.push(Edge {
                id: edge_id,
                source,
                target,
                weight,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            });
            graph.edge_creation_order.push(edge_id);
            edge_id += 1;
        }
        graph.next_edge_id = edge_id;

        for (id, neighbors) in (1..=num_nodes).zip(adjacency.into_iter().skip(1)) {
            graph.nodes.insert(
                id,
                Node {
                    id,
                    label: None,
                    attributes: None,
                    types: 0,
                    time: None,
                },
            );
            graph.adjacency_list.insert(id, neighbors);
            graph.node_creation_order.push(id);
        }
        graph.next_node_id = num_nodes + 1;
        Ok(graph)
    }

    /// Add a node to the graph
    fn add_node(&mut self, node: Node) -> PyResult<u64> {
        // IDs and labels are unique: check both before changing anything (an existing ID used to
        // overwrite that node, and a repeated label left the earlier node unreachable by label)
        if node.id != 0 && self.nodes.contains_key(&node.id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node with ID {} already exists",
                node.id
            )));
        }
        if let Some(ref label) = node.label {
            if self.node_labels.contains_key(label) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node with label '{}' already exists",
                    label
                )));
            }
        }
        self.insert_node(node)
    }

    /// Add many nodes at once, in order, with each node's attributes (or `None`) and ID (0 for
    /// the next free one) if given. Nothing is added if a label or ID is already taken, by the
    /// graph or earlier in the batch.
    #[pyo3(signature = (labels, attributes=None, ids=None))]
    fn add_nodes_from(
        &mut self,
        labels: Vec<Option<String>>,
        attributes: Option<Vec<Option<Py<PyDict>>>>,
        ids: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let n = labels.len();
        if attributes.as_ref().is_some_and(|a| a.len() != n)
            || ids.as_ref().is_some_and(|i| i.len() != n)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "labels, attributes and ids must have the same length",
            ));
        }
        let mut batch_labels: FxHashSet<&str> = FxHashSet::default();
        for label in labels.iter().flatten() {
            if self.node_labels.contains_key(label.as_str()) || !batch_labels.insert(label) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node with label '{}' already exists",
                    label
                )));
            }
        }
        if let Some(ids) = &ids {
            // The IDs the nodes would get one at a time, so an assigned ID can't collide with
            // one given later in the batch
            let mut next = self.next_node_id;
            let mut batch_ids: FxHashSet<u64> = FxHashSet::default();
            for &id in ids {
                let id = if id == 0 { next } else { id };
                next = next.max(id + 1);
                if self.nodes.contains_key(&id) || !batch_ids.insert(id) {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Node with ID {} already exists",
                        id
                    )));
                }
            }
        }
        drop(batch_labels);

        self.nodes.reserve(n);
        self.node_labels.reserve(n);
        self.adjacency_list.reserve(n);
        self.node_creation_order.reserve(n);
        let mut attributes = attributes.map(|a| a.into_iter());
        let mut next = self.next_node_id;
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for (i, label) in labels.into_iter().enumerate() {
            let id = ids.as_ref().map_or(0, |ids| ids[i]);
            let id = if id == 0 { next } else { id };
            next = next.max(id + 1);
            nodes.push(Node {
                id,
                label,
                attributes: attributes.as_mut().and_then(|a| a.next().flatten()),
                types: 0,
                time: None,
            });
        }
        self.time_nodes(&mut nodes)?;
        for node in nodes {
            self.store_node(node);
        }
        Ok(())
    }

    /// Add `n` nodes for a structural generator, with the next free IDs in order: labelled
    /// `labels` if given, otherwise each by its own ID as text if `numbered`, otherwise not at
    /// all, and with each node's attributes (or `None`) if given. Returns `None`, or, adding
    /// nothing, the labels the graph already has (none if a label is only repeated in `labels`).
    #[pyo3(name = "_add_generated_nodes", signature = (n, numbered, labels=None, attributes=None))]
    fn add_generated_nodes(
        &mut self,
        n: usize,
        numbered: bool,
        labels: Option<Vec<String>>,
        attributes: Option<Vec<Option<Py<PyDict>>>>,
    ) -> PyResult<Option<Vec<String>>> {
        if labels.as_ref().is_some_and(|l| l.len() != n)
            || attributes.as_ref().is_some_and(|a| a.len() != n)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "labels and attributes must have one entry per node",
            ));
        }
        let start = self.next_node_id;
        let mut attributes = attributes.map(|a| a.into_iter());
        let mut nodes: Vec<Node> = (start..start + n as u64)
            .map(|id| Node {
                id,
                label: None,
                attributes: attributes.as_mut().and_then(|a| a.next().flatten()),
                types: 0,
                time: None,
            })
            .collect();
        self.time_nodes(&mut nodes)?;
        let labels = labels.or_else(|| {
            numbered.then(|| (start..start + n as u64).map(|id| id.to_string()).collect())
        });
        if let Some(labels) = &labels {
            // Map the labels to their IDs-to-be, stopping at one the graph has or one repeated
            // in `labels` (labels made from distinct IDs can't repeat)
            self.node_labels.reserve(n);
            let mut id = start;
            let clash = labels.iter().position(|label| {
                if let Some(earlier) = self.node_labels.insert(label.clone(), id) {
                    if earlier < start {
                        // The graph's own node: give the label back
                        self.node_labels.insert(label.clone(), earlier);
                    }
                    return true;
                }
                id += 1;
                false
            });
            if let Some(k) = clash {
                // Labels before the clash were all new (a repeat is among them)
                for label in &labels[..k] {
                    self.node_labels.remove(label.as_str());
                }
                let taken: Vec<String> = labels
                    .iter()
                    .filter(|label| self.node_labels.contains_key(label.as_str()))
                    .cloned()
                    .collect();
                return Ok(Some(taken));
            }
        }

        self.nodes.reserve(n);
        self.adjacency_list.reserve(n);
        self.node_creation_order.reserve(n);
        let mut labels = labels.map(|l| l.into_iter());
        for mut node in nodes {
            let id = node.id;
            node.label = labels.as_mut().and_then(|l| l.next());
            self.node_creation_order.push(id);
            self.nodes.insert(id, node);
            self.adjacency_list.entry(id).or_default();
        }
        self.next_node_id = start + n as u64;
        Ok(None)
    }

    /// Add an edge from `node_ids[i]` to `node_ids[j]` for each `(i, j)` of `pairs`, a list of
    /// tuples or an `IndexPairs`, at once, with `rel` as each edge's relationship type if given.
    /// Returns `false`, adding nothing, unless every pair is two integer indexes into
    /// `node_ids` (not negative) and every node of `node_ids` exists.
    #[pyo3(name = "_add_index_edges", signature = (node_ids, pairs, rel=None))]
    fn add_index_edges(
        &mut self,
        py: Python,
        node_ids: Vec<u64>,
        pairs: &Bound<'_, PyAny>,
        rel: Option<&str>,
    ) -> PyResult<bool> {
        if !node_ids.iter().all(|id| self.nodes.contains_key(id)) {
            return Ok(false);
        }
        let mut ends: Vec<(u64, u64)> = Vec::new();
        if let Ok(pairs) = pairs.downcast::<crate::algorithms::generators::IndexPairs>() {
            ends.reserve(pairs.get().0.len());
            for &(i, j) in &pairs.get().0 {
                let (Some(&source), Some(&target)) = (node_ids.get(i), node_ids.get(j)) else {
                    return Ok(false);
                };
                ends.push((source, target));
            }
        } else if let Ok(pairs) = pairs.downcast::<PyList>() {
            ends.reserve(pairs.len());
            for pair in pairs.iter() {
                let Ok(pair) = pair.downcast::<PyTuple>() else {
                    return Ok(false);
                };
                if pair.len() != 2 {
                    return Ok(false);
                }
                let index = |k: usize| -> Option<u64> {
                    let i: usize = pair.get_borrowed_item(k).ok()?.extract().ok()?;
                    node_ids.get(i).copied()
                };
                let (Some(source), Some(target)) = (index(0), index(1)) else {
                    return Ok(false);
                };
                ends.push((source, target));
            }
        } else {
            return Ok(false);
        }

        let mut attributes = Vec::new();
        if let Some(rel) = rel {
            attributes.reserve(ends.len());
            for _ in 0..ends.len() {
                let dict = PyDict::new(py);
                dict.set_item("rel", rel)?;
                attributes.push(Some(dict.unbind()));
            }
        }
        self.insert_edges(&ends, attributes.into_iter())?;
        Ok(true)
    }

    /// Build this empty graph from `edges`, a list of `(source, target)` tuples of node labels
    /// given as strings or integers (which stand for their decimal text), for
    /// `Graph.from_edges()`. The nodes are the `initial` labels, with their `attributes` if
    /// given, then every other endpoint in order of first appearance. Returns the labels (the
    /// given string objects where there are some) and the positions among them of each edge's
    /// source and target, as native-endian 32-bit integers (64-bit if there are more than 2^32
    /// labels); or `None`, adding nothing, if the graph isn't empty or an item of `edges` isn't
    /// such a tuple.
    #[pyo3(name = "_add_label_pairs", signature = (edges, initial, attributes=None))]
    fn add_label_pairs<'py>(
        &mut self,
        py: Python<'py>,
        edges: &Bound<'py, PyList>,
        initial: Vec<Bound<'py, PyString>>,
        attributes: Option<Vec<Option<Py<PyDict>>>>,
    ) -> PyResult<Option<(Vec<Bound<'py, PyString>>, Py<PyBytes>, Py<PyBytes>)>> {
        use pyo3::types::PyInt;
        if !self.nodes.is_empty() || !self.edges.is_empty() {
            return Ok(None);
        }
        // The position of a label among `labels`, adding it if it's new, found by the hash of
        // its text (so no copy of the text is kept as a key, and a repeat of the same string
        // object needs no comparison); `None` for a label that isn't valid UTF-8, or one whose
        // hash is shared with a different label, both left to the general path of
        // `from_edges()`
        fn locate<'py>(
            string: &Bound<'py, PyString>,
            labels: &mut Vec<Bound<'py, PyString>>,
            by_hash: &mut FxHashMap<u64, usize>,
        ) -> Option<usize> {
            use std::collections::hash_map::Entry;
            use std::hash::BuildHasher;
            let text = string.to_str().ok()?;
            match by_hash.entry(rustc_hash::FxBuildHasher.hash_one(text)) {
                Entry::Occupied(entry) => {
                    let at = *entry.get();
                    let known = &labels[at];
                    (known.is(string) || known.to_str().ok()? == text).then_some(at)
                }
                Entry::Vacant(entry) => {
                    entry.insert(labels.len());
                    labels.push(string.clone());
                    Some(labels.len() - 1)
                }
            }
        }
        let mut by_hash: FxHashMap<u64, usize> = FxHashMap::default();
        // Positions of the integer labels seen so far
        let mut by_number: FxHashMap<i64, usize> = FxHashMap::default();
        let mut labels: Vec<Bound<'py, PyString>> = Vec::with_capacity(initial.len());
        for label in &initial {
            if locate(label, &mut labels, &mut by_hash).is_none() {
                return Ok(None);
            }
        }
        let mut ends: Vec<usize> = Vec::with_capacity(2 * edges.len());
        for item in edges.iter() {
            let Ok(pair) = item.downcast_exact::<PyTuple>() else {
                return Ok(None);
            };
            if pair.len() != 2 {
                return Ok(None);
            }
            for k in 0..2 {
                let end = pair.get_borrowed_item(k)?;
                let at = if let Ok(string) = end.downcast_exact::<PyString>() {
                    locate(string, &mut labels, &mut by_hash)
                } else if end.downcast_exact::<PyInt>().is_ok() {
                    let Ok(number) = end.extract::<i64>() else {
                        return Ok(None);
                    };
                    match by_number.get(&number) {
                        Some(&at) => Some(at),
                        None => {
                            let string = PyString::new(py, &number.to_string());
                            let at = locate(&string, &mut labels, &mut by_hash);
                            if let Some(at) = at {
                                by_number.insert(number, at);
                            }
                            at
                        }
                    }
                } else {
                    None
                };
                let Some(at) = at else {
                    return Ok(None);
                };
                ends.push(at);
            }
        }

        let n = labels.len();
        let first = self.next_node_id;
        self.nodes.reserve(n);
        self.node_labels.reserve(n);
        self.adjacency_list.reserve(n);
        self.node_creation_order.reserve(n);
        let mut attributes = attributes.map(|a| a.into_iter());
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for (label, id) in labels.iter().zip(first..) {
            nodes.push(Node {
                id,
                label: Some(label.to_str()?.to_owned()),
                attributes: attributes.as_mut().and_then(|a| a.next().flatten()),
                types: 0,
                time: None,
            });
        }
        self.time_nodes(&mut nodes)?;
        for node in nodes {
            self.store_node(node);
        }
        let pairs: Vec<(u64, u64)> = ends
            .chunks_exact(2)
            .map(|pair| (first + pair[0] as u64, first + pair[1] as u64))
            .collect();
        self.insert_edges(&pairs, std::iter::empty())?;

        let wide = n > 1 << 32;
        let width = if wide { 8 } else { 4 };
        let mut sources = Vec::with_capacity(edges.len() * width);
        let mut targets = Vec::with_capacity(edges.len() * width);
        for (k, &at) in ends.iter().enumerate() {
            let bytes = if k % 2 == 0 {
                &mut sources
            } else {
                &mut targets
            };
            if wide {
                bytes.extend_from_slice(&(at as u64).to_ne_bytes());
            } else {
                bytes.extend_from_slice(&(at as u32).to_ne_bytes());
            }
        }
        Ok(Some((
            labels,
            PyBytes::new(py, &sources).unbind(),
            PyBytes::new(py, &targets).unbind(),
        )))
    }

    /// Add an edge to the graph
    fn add_edge(&mut self, edge: Edge) -> PyResult<u64> {
        check_edge_weight(edge.weight)?;
        // Ensure nodes exist
        if !self.nodes.contains_key(&edge.source) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Source node {} does not exist",
                edge.source
            )));
        }
        if !self.nodes.contains_key(&edge.target) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Target node {} does not exist",
                edge.target
            )));
        }
        self.insert_edge(edge)
    }

    /// Add many edges at once, in order: edge i joins the nodes with IDs `sources[i]` and
    /// `targets[i]`, with `weights[i]`, `attributes[i]` and `ids[i]` (0 for the next free ID) if
    /// given. Nothing is added if an end doesn't exist or a weight is NaN.
    #[pyo3(signature = (sources, targets, weights=None, attributes=None, ids=None))]
    fn add_edges_from(
        &mut self,
        sources: Vec<u64>,
        targets: Vec<u64>,
        weights: Option<Vec<Option<f64>>>,
        attributes: Option<Vec<Option<Py<PyDict>>>>,
        ids: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let m = sources.len();
        if targets.len() != m
            || weights.as_ref().is_some_and(|w| w.len() != m)
            || attributes.as_ref().is_some_and(|a| a.len() != m)
            || ids.as_ref().is_some_and(|i| i.len() != m)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "sources, targets, weights, attributes and ids must have the same length",
            ));
        }
        for (&source, &target) in sources.iter().zip(&targets) {
            if !self.nodes.contains_key(&source) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Source node {} does not exist",
                    source
                )));
            }
            if !self.nodes.contains_key(&target) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Target node {} does not exist",
                    target
                )));
            }
        }
        for &weight in weights.iter().flatten() {
            check_edge_weight(weight)?;
        }

        self.edges.reserve(m);
        self.edge_creation_order.reserve(m);
        let mut weights = weights.map(|w| w.into_iter());
        let mut attributes = attributes.map(|a| a.into_iter());
        let mut next = self.next_edge_id;
        let mut make = |i: usize| {
            let id = ids.as_ref().map_or(0, |ids| ids[i]);
            let id = if id == 0 { next } else { id };
            next = next.max(id + 1);
            Edge {
                id,
                source: sources[i],
                target: targets[i],
                weight: weights.as_mut().and_then(|w| w.next().flatten()),
                attributes: attributes.as_mut().and_then(|a| a.next().flatten()),
                types: 0,
                time: None,
                key: None,
            }
        };
        if self.time.is_some() || self.edge_key.is_some() {
            // Every edge's time is read, and its key checked, before any edge is stored
            let mut edges: Vec<Edge> = (0..m).map(&mut make).collect();
            self.time_edges(&mut edges)?;
            self.check_new_keys(&edges)?;
            for edge in edges {
                self.store_edge(edge);
            }
        } else {
            for i in 0..m {
                let edge = make(i);
                self.store_edge(edge);
            }
        }
        Ok(())
    }

    /// Add the entries of the Matrix Market coordinate file at `path` as edges, with their
    /// values as the weights if the graph is weighted, making a node for each row and column
    /// number used, in ascending order and labeled with the number (counted from 0). Returns the
    /// labels of the new nodes and, for the step log, the IDs of every edge's source and target,
    /// as native-endian 32-bit integers (64-bit if the IDs reach 2^32).
    #[pyo3(name = "_add_matrix_market")]
    fn add_matrix_market(
        &mut self,
        py: Python,
        path: &str,
    ) -> PyResult<(Vec<String>, Py<PyBytes>, Py<PyBytes>)> {
        let entries = crate::matrix_market::read_entries(path, self.weighted)?;
        for &value in entries.values.iter().flatten() {
            check_edge_weight(Some(value))?;
        }
        let ends = || entries.rows.iter().chain(&entries.cols).copied();
        let m = entries.rows.len();

        // Number the nodes: through a table over the range of numbers used when that is no
        // more than twice the entries, otherwise by searching the sorted numbers
        let first = self.next_node_id;
        let (low, high) = ends().fold((i64::MAX, i64::MIN), |(l, h), v| (l.min(v), h.max(v)));
        let span = (high as i128 - low as i128 + 1).max(0) as u128;
        let mut labels = Vec::new();
        let mut table: Vec<u64> = Vec::new();
        let mut sorted: Vec<i64> = Vec::new();
        if span <= 2 * m as u128 + 1024 {
            table = vec![0; span as usize];
            for v in ends() {
                table[(v - low) as usize] = 1;
            }
            let mut id = first;
            for (offset, slot) in table.iter_mut().enumerate() {
                if *slot != 0 {
                    *slot = id;
                    id += 1;
                    labels.push((low + offset as i64).to_string());
                }
            }
        } else {
            sorted = ends().collect();
            sorted.sort_unstable();
            sorted.dedup();
            labels = sorted.iter().map(|v| v.to_string()).collect();
        }
        let id_of = |v: i64| -> u64 {
            if table.is_empty() {
                first + sorted.binary_search(&v).unwrap_or_default() as u64
            } else {
                table[(v - low) as usize]
            }
        };

        if let Some(label) = labels
            .iter()
            .find(|l| self.node_labels.contains_key(l.as_str()))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node with label '{}' already exists",
                label
            )));
        }
        self.nodes.reserve(labels.len());
        self.node_labels.reserve(labels.len());
        self.adjacency_list.reserve(labels.len());
        self.node_creation_order.reserve(labels.len());
        for label in &labels {
            self.insert_node(Node {
                id: 0,
                label: Some(label.clone()),
                attributes: None,
                types: 0,
                time: None,
            })?;
        }

        let wide = self.next_node_id > 1 << 32;
        let width = if wide { 8 } else { 4 };
        let mut sources = Vec::with_capacity(m * width);
        let mut targets = Vec::with_capacity(m * width);
        self.edges.reserve(m);
        self.edge_creation_order.reserve(m);
        for i in 0..m {
            let (source, target) = (id_of(entries.rows[i]), id_of(entries.cols[i]));
            for (id, bytes) in [(source, &mut sources), (target, &mut targets)] {
                if wide {
                    bytes.extend_from_slice(&id.to_ne_bytes());
                } else {
                    bytes.extend_from_slice(&(id as u32).to_ne_bytes());
                }
            }
            self.insert_edge(Edge {
                id: 0,
                source,
                target,
                weight: entries.values.as_ref().map(|values| values[i]),
                attributes: None,
                types: 0,
                time: None,
                key: None,
            })?;
        }
        Ok((
            labels,
            PyBytes::new(py, &sources).unbind(),
            PyBytes::new(py, &targets).unbind(),
        ))
    }

    /// Get the number of nodes
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Get the number of edges
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Get node ID from label
    ///
    /// # Arguments
    /// * `label` - The label to look up
    ///
    /// # Returns
    /// The node ID associated with the label, or an error if not found
    pub fn id_from_label(&self, label: &str) -> PyResult<u64> {
        self.node_labels.get(label).copied().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("No node with label '{}'", label))
        })
    }

    /// Get node label from ID
    ///
    /// # Arguments
    /// * `node_id` - The node ID to look up
    ///
    /// # Returns
    /// The label associated with the node ID, or None if the node has no label
    pub fn label_from_id(&self, node_id: u64) -> PyResult<Option<String>> {
        Ok(self.nodes.get(&node_id).and_then(|n| n.label.clone()))
    }

    /// The node ID of each of `nodes`, an int ID or a label, or `None` if any of them isn't
    /// one: a bool, another type, or an ID or label not in the graph
    pub fn resolve_node_ids(&self, nodes: Vec<Bound<'_, PyAny>>) -> Option<Vec<u64>> {
        nodes.iter().map(|node| self.resolve_node(node)).collect()
    }

    /// `resolve_node_ids()` for both nodes of each pair
    #[allow(clippy::type_complexity)]
    pub fn resolve_node_pairs(
        &self,
        pairs: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    ) -> Option<Vec<(u64, u64)>> {
        pairs
            .iter()
            .map(|(u, v)| Some((self.resolve_node(u)?, self.resolve_node(v)?)))
            .collect()
    }

    /// A partition given as groups of nodes (int IDs or labels) as `{node ID: group}`, in the
    /// order listed, with the nonempty groups numbered 0, 1, ...; or `None` if a node doesn't
    /// resolve (see `resolve_node_ids()`) or is listed twice. With `labelled`, also the same
    /// partition as `by_label_or_id()` gives it, its keys the given label strings where there
    /// are some.
    #[pyo3(signature = (groups, labelled=false))]
    #[allow(clippy::type_complexity)]
    pub fn membership_from_groups<'py>(
        &self,
        py: Python<'py>,
        groups: Vec<Bound<'py, PyAny>>,
        labelled: bool,
    ) -> PyResult<Option<(Bound<'py, PyDict>, Option<Bound<'py, PyDict>>)>> {
        let Some(listed) = self.list_groups(&groups, labelled)? else {
            return Ok(None);
        };
        let membership = PyDict::new(py);
        for &(id, code, _) in &listed.nodes {
            membership.set_item(id, code)?;
        }
        let by_label = if labelled {
            Some(self.listed_by_label(py, &listed)?)
        } else {
            None
        };
        Ok(Some((membership, by_label)))
    }

    /// `membership` (`{node ID: value}`) keyed by `labels_or_ids()` instead, in node ID order,
    /// or `None` if a key isn't a node's ID
    pub fn by_label_or_id<'py>(
        &self,
        py: Python<'py>,
        membership: &Bound<'py, PyDict>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        // Slots run in node ID order
        let slots = NodeSlots::new(self);
        let mut entries: Vec<Option<(u64, Bound<'py, PyAny>)>> = vec![None; slots.len];
        for (node, value) in membership.iter() {
            let Some((id, slot)) = node
                .extract::<u64>()
                .ok()
                .and_then(|id| Some((id, slots.get(id)?)))
            else {
                return Ok(None);
            };
            entries[slot] = Some((id, value));
        }
        let out = PyDict::new(py);
        for (id, value) in entries.into_iter().flatten() {
            let Some(node) = self.nodes.get(&id) else {
                return Ok(None);
            };
            match &node.label {
                Some(label) if !label.is_empty() => {
                    out.set_item(pyo3::types::PyString::new(py, label), value)?
                }
                _ => out.set_item(id.to_string(), value)?,
            }
        }
        Ok(Some(out))
    }

    /// The label of each node for display, falling back to the ID when it has no label (or an
    /// empty one), or `None` if any ID isn't in the graph
    pub fn labels_or_ids(&self, node_ids: Vec<u64>) -> Option<Vec<String>> {
        node_ids
            .iter()
            .map(|id| self.nodes.get(id).map(|node| node.label_or_id()))
            .collect()
    }

    /// `labels_or_ids()` for the two ends of each edge, or `None` if any ID isn't an edge's
    pub fn edge_end_labels_or_ids(&self, edge_ids: Vec<u64>) -> Option<Vec<(String, String)>> {
        let ends = |edge: &Edge| -> Option<(String, String)> {
            let source = self.nodes.get(&edge.source)?.label_or_id();
            Some((source, self.nodes.get(&edge.target)?.label_or_id()))
        };
        self.edges_by_ids(&edge_ids)
            .into_iter()
            .map(|edge| ends(edge?))
            .collect()
    }

    /// The ID the next auto-assigned node will get (IDs of deleted nodes are never reused)
    #[getter]
    pub fn next_node_id(&self) -> u64 {
        self.next_node_id
    }

    /// The edges at a node as `(edge ID, other endpoint)` pairs, in edge creation order, for the
    /// Cypher matcher. `direction` follows the stored orientation, also in undirected graphs
    /// (where it is the order the endpoints were given in): `"out"` lists the edges with the
    /// node as source, `"in"` those with it as target, and `"both"` lists the `"out"` edges and
    /// then the `"in"` ones, with each self-loop once.
    #[pyo3(name = "_incident_edges")]
    pub fn incident_edges(&self, node_id: u64, direction: &str) -> PyResult<Vec<(u64, u64)>> {
        let (out, inward) = match direction {
            "out" => (true, false),
            "in" => (false, true),
            "both" => (true, true),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid direction '{}'. Must be 'out', 'in', or 'both'",
                    direction
                )))
            }
        };
        if !self.nodes.contains_key(&node_id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node {} does not exist",
                node_id
            )));
        }
        Ok(self.incident_pairs(node_id, out, inward))
    }

    /// Run a Cypher match program (see `crate::cypher` and `Matcher` in `cypher.py`). Gives the
    /// list of matches as tuples, at most `limit` of them, or with `count_only`, the number of
    /// matches and the first one (or `None`). With `table=(sort, columns)`, gives the matches
    /// as columns instead, sorted (see `Matcher.table()`). With `inputs`, a list of tuples of
    /// values for the first slots, the search runs once for each of them in turn.
    #[pyo3(
        name = "_cypher_match",
        signature = (program, limit=None, count_only=false, table=None, inputs=None)
    )]
    pub fn cypher_match(
        &self,
        py: Python,
        program: &Bound<'_, PyAny>,
        limit: Option<usize>,
        count_only: bool,
        table: Option<&Bound<'_, PyAny>>,
        inputs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        crate::cypher::run(self, py, program, limit, count_only, table, inputs)
    }

    /// For the schema check of `match()` (see `schema_problems()` in `cypher.py`): which of
    /// `labels` some node has (with `nodes=False`, which relationship types some edge has), and
    /// for each `(labels, keys)` group, which of the keys some node with one of the labels has
    /// (any node, for `None`). It stops looking once it has found them all.
    #[pyo3(name = "_cypher_schema_found", signature = (nodes, label_key, labels, groups))]
    pub fn cypher_schema_found(
        &self,
        py: Python,
        nodes: bool,
        label_key: Option<String>,
        labels: Vec<String>,
        groups: Vec<(Option<Vec<String>>, Vec<String>)>,
    ) -> PyResult<(Vec<bool>, Vec<Vec<bool>>)> {
        crate::cypher::schema_found(self, py, nodes, label_key.as_deref(), &labels, &groups)
    }

    /// The labels of the nodes (with `nodes=False`, the types of the edges), each with the
    /// property keys of the nodes that have it, sorted; `None` stands for the nodes with no label
    #[pyo3(name = "_cypher_schema_names", signature = (nodes, label_key))]
    pub fn cypher_schema_names(
        &self,
        py: Python,
        nodes: bool,
        label_key: Option<String>,
    ) -> PyResult<Vec<(Option<String>, Vec<String>)>> {
        crate::cypher::schema_names(self, py, nodes, label_key.as_deref())
    }

    /// A mark for `_discard_additions()`: the lengths of the node and edge creation logs and
    /// both ID counters
    #[pyo3(name = "_addition_mark")]
    pub fn addition_mark(&self) -> (usize, usize, u64, u64) {
        (
            self.node_creation_order.len(),
            self.edge_creation_order.len(),
            self.next_node_id,
            self.next_edge_id,
        )
    }

    /// Remove every node and edge added since `_addition_mark()` returned `mark` (with the edges
    /// touching those nodes) and restore the ID counters, in one pass. Deletions made since the
    /// mark are not undone.
    #[pyo3(name = "_discard_additions")]
    pub fn discard_additions(&mut self, mark: (usize, usize, u64, u64)) {
        let (node_len, edge_len, next_node, next_edge) = mark;
        let node_len = node_len.min(self.node_creation_order.len());
        let edge_len = edge_len.min(self.edge_creation_order.len());
        let new_nodes: FxHashSet<u64> = self.node_creation_order[node_len..]
            .iter()
            .copied()
            .collect();
        let new_edges: FxHashSet<u64> = self.edge_creation_order[edge_len..]
            .iter()
            .copied()
            .collect();

        let mut removed: Vec<Edge> = Vec::new();
        let mut kept: Vec<Edge> = Vec::with_capacity(self.edges.len());
        for edge in self.edges.drain(..) {
            if new_edges.contains(&edge.id)
                || new_nodes.contains(&edge.source)
                || new_nodes.contains(&edge.target)
            {
                removed.push(edge);
            } else {
                kept.push(edge);
            }
        }
        self.edges = kept;

        // Each added edge appended its endpoints to the adjacency lists, so taking out the last
        // occurrence, newest edge first, restores the lists of the surviving nodes exactly
        fn drop_last(list: Option<&mut Vec<u64>>, value: u64) {
            if let Some(list) = list {
                if let Some(pos) = list.iter().rposition(|&n| n == value) {
                    list.remove(pos);
                }
            }
        }
        for edge in removed.iter().rev() {
            if !new_nodes.contains(&edge.source) {
                drop_last(self.adjacency_list.get_mut(&edge.source), edge.target);
            }
            if !self.directed && !new_nodes.contains(&edge.target) {
                drop_last(self.adjacency_list.get_mut(&edge.target), edge.source);
            }
            self.selected_edges.remove(&edge.id);
        }

        for id in &new_nodes {
            if let Some(node) = self.nodes.remove(id) {
                if let Some(label) = node.label {
                    if self.node_labels.get(&label) == Some(id) {
                        self.node_labels.remove(&label);
                    }
                }
            }
            self.adjacency_list.remove(id);
            self.selected_nodes.remove(id);
        }

        self.node_creation_order.truncate(node_len);
        self.edge_creation_order.truncate(edge_len);
        // Every ID handed out since the mark is gone again, so the counters can rewind
        if !self.nodes.keys().any(|&id| id >= next_node) {
            self.next_node_id = next_node;
            self.deleted_node_ids.retain(|&id| id < next_node);
        }
        if !self.edges.iter().any(|e| e.id >= next_edge) {
            self.next_edge_id = next_edge;
            self.deleted_edge_ids.retain(|&id| id < next_edge);
        }
        self.invalidate_edge_index();
    }

    /// Give the nodes and edges added since `_addition_mark()` returned `mark` the type records
    /// `nodes` and `edges` (see `Node::types`)
    #[pyo3(name = "_stamp_types")]
    fn stamp_types(&mut self, mark: (usize, usize, u64, u64), nodes: u32, edges: u32) {
        let (node_len, edge_len, _, next_edge) = mark;
        for id in self.node_creation_order.get(node_len..).unwrap_or_default() {
            if let Some(node) = self.nodes.get_mut(id) {
                node.types = nodes;
            }
        }
        // Added edges are at the end of `edges`, unless a removal since moved them
        let mut left = self.edge_creation_order.len().saturating_sub(edge_len);
        for edge in self.edges.iter_mut().rev() {
            if left == 0 {
                break;
            }
            if edge.id >= next_edge {
                edge.types = edges;
                left -= 1;
            }
        }
    }

    /// The type records of the nodes (or, with `nodes` false, the edges) with these IDs, 0 for
    /// one without a record or a missing one; with `distinct`, each record once, in order
    #[pyo3(name = "_types_of")]
    fn types_of(&self, nodes: bool, ids: Vec<u64>, distinct: bool) -> Vec<u32> {
        let mut types: Vec<u32> = ids
            .iter()
            .map(|&id| {
                if nodes {
                    self.nodes.get(&id).map_or(0, |n| n.types)
                } else {
                    self.edge_position(id).map_or(0, |p| self.edges[p].types)
                }
            })
            .collect();
        if distinct {
            types.sort_unstable();
            types.dedup();
        }
        types
    }

    /// Give the nodes (or, with `nodes` false, the edges) with these IDs the type records
    /// `types`, one for each
    #[pyo3(name = "_set_types")]
    fn set_types(&mut self, nodes: bool, ids: Vec<u64>, types: Vec<u32>) {
        for (id, types) in ids.into_iter().zip(types) {
            if nodes {
                if let Some(node) = self.nodes.get_mut(&id) {
                    node.types = types;
                }
            } else if let Some(position) = self.edge_position(id) {
                self.edges[position].types = types;
            }
        }
    }

    /// What was added since `_addition_mark()` returned `mark`, and is still there, for the step
    /// log. Returns the labels of the added nodes (a node's ID, as text, if it has no label),
    /// followed by those of the older nodes the added edges touch; how many of the labels are
    /// the added nodes'; and the positions among the labels of each added edge's source and
    /// target, oldest edge first, as native-endian 32-bit integers (64-bit if there are more
    /// than 2^32 labels).
    #[pyo3(name = "_additions_since")]
    fn additions_since<'py>(
        &self,
        py: Python<'py>,
        mark: (usize, usize, u64, u64),
    ) -> (Vec<Bound<'py, PyString>>, usize, Py<PyBytes>, Py<PyBytes>) {
        let (node_len, edge_len, next_node, _) = mark;
        let new_nodes = self.node_creation_order.get(node_len..).unwrap_or_default();
        let mut labels: Vec<Bound<'py, PyString>> = Vec::new();
        // Each listed node's position among the labels: in a table for the IDs handed out since
        // the mark (usually all the added nodes), otherwise in a map
        let span = self.next_node_id.saturating_sub(next_node) as usize;
        let span = if span <= 2 * new_nodes.len() + 64 {
            span
        } else {
            0
        };
        let mut table: Vec<usize> = vec![usize::MAX; span];
        let mut map: FxHashMap<u64, usize> = FxHashMap::default();
        let mut text = String::new();
        let mut position = |id: u64, labels: &mut Vec<Bound<'py, PyString>>| -> usize {
            let slot = match id.checked_sub(next_node) {
                Some(offset) if (offset as usize) < span => &mut table[offset as usize],
                _ => map.entry(id).or_insert(usize::MAX),
            };
            if *slot != usize::MAX {
                return *slot;
            }
            *slot = labels.len();
            labels.push(match self.nodes.get(&id).and_then(|n| n.label.as_deref()) {
                Some(label) if !label.is_empty() => PyString::new(py, label),
                _ => {
                    use std::fmt::Write;
                    text.clear();
                    let _ = write!(text, "{id}");
                    PyString::new(py, &text)
                }
            });
            *slot
        };
        for &id in new_nodes {
            if self.nodes.contains_key(&id) {
                position(id, &mut labels);
            }
        }
        let added = labels.len();

        // Edges are only appended, and removing one keeps the order of the rest, so the added
        // edges still there are the run of them at the end. Every edge older than the mark has
        // an ID below the counter's value then, so when no edge since has been given a lower
        // ID, the new edges are those with IDs from that value on.
        let new_edge_ids = self.edge_creation_order.get(edge_len..).unwrap_or_default();
        let next_edge = mark.3;
        let new_edges: FxHashSet<u64> = if new_edge_ids.iter().all(|&id| id >= next_edge) {
            FxHashSet::default()
        } else {
            new_edge_ids.iter().copied().collect()
        };
        let is_new = |id: u64| {
            if new_edges.is_empty() {
                id >= next_edge
            } else {
                new_edges.contains(&id)
            }
        };
        let count = self.edges.iter().rev().take_while(|e| is_new(e.id)).count();
        let mut ends: Vec<usize> = Vec::with_capacity(2 * count);
        for edge in &self.edges[self.edges.len() - count..] {
            for id in [edge.source, edge.target] {
                ends.push(position(id, &mut labels));
            }
        }

        let wide = labels.len() > 1 << 32;
        let width = if wide { 8 } else { 4 };
        let mut sources = Vec::with_capacity(count * width);
        let mut targets = Vec::with_capacity(count * width);
        for (k, &at) in ends.iter().enumerate() {
            let bytes = if k % 2 == 0 {
                &mut sources
            } else {
                &mut targets
            };
            if wide {
                bytes.extend_from_slice(&(at as u64).to_ne_bytes());
            } else {
                bytes.extend_from_slice(&(at as u32).to_ne_bytes());
            }
        }
        (
            labels,
            added,
            PyBytes::new(py, &sources).unbind(),
            PyBytes::new(py, &targets).unbind(),
        )
    }

    /// Rename nodes atomically.
    ///
    /// `mapping` pairs node IDs with their new labels. Every ID must exist, and after renaming
    /// all labels must still be unique; otherwise nothing changes and `ValueError` is raised.
    /// Node IDs, attributes and edges are untouched.
    pub fn relabel_nodes(&mut self, mapping: Vec<(u64, String)>) -> PyResult<()> {
        let mut renamed: FxHashMap<u64, String> = FxHashMap::default();
        for (id, label) in mapping {
            if !self.nodes.contains_key(&id) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node {} does not exist",
                    id
                )));
            }
            renamed.insert(id, label);
        }
        // New labels must not collide with each other or with labels that are kept
        let mut seen: FxHashMap<&str, u64> = FxHashMap::default();
        for (id, label) in &renamed {
            if let Some(other) = seen.insert(label.as_str(), *id) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Nodes {} and {} would both be labeled '{}'",
                    other, id, label
                )));
            }
            if let Some(&owner) = self.node_labels.get(label) {
                if !renamed.contains_key(&owner) {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Label '{}' is already used by node {}",
                        label, owner
                    )));
                }
            }
        }
        for id in renamed.keys() {
            if let Some(old) = self.nodes.get(id).and_then(|n| n.label.clone()) {
                self.node_labels.remove(&old);
            }
        }
        for (id, label) in renamed {
            self.node_labels.insert(label.clone(), id);
            if let Some(node) = self.nodes.get_mut(&id) {
                node.label = Some(label);
            }
        }
        Ok(())
    }

    /// Check if a node with the given ID exists
    ///
    /// # Arguments
    /// * `node_id` - The node ID to check
    ///
    /// # Returns
    /// True if the node exists, false otherwise
    #[inline]
    pub fn has_node_id(&self, node_id: u64) -> bool {
        self.nodes.contains_key(&node_id)
    }

    /// Check if a node with the given label exists
    ///
    /// # Arguments
    /// * `label` - The label to check
    ///
    /// # Returns
    /// True if a node with this label exists, false otherwise
    pub fn has_node_label(&self, label: &str) -> bool {
        self.node_labels.contains_key(label)
    }

    /// Get all node labels as a dictionary mapping ID -> label
    ///
    /// # Returns
    /// A Python dict mapping node IDs to their labels (only for nodes that have labels)
    pub fn get_all_labels(&self, py: Python) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        for (node_id, node) in &self.nodes {
            if let Some(ref label) = node.label {
                dict.set_item(node_id, label)?;
            }
        }
        Ok(dict.into())
    }

    /// Check if the graph contains any cycles
    ///
    /// Uses depth-first search to detect cycles in the graph.
    pub fn has_cycles(&self) -> bool {
        crate::algorithms::cycles::has_cycle(self)
    }

    /// Get neighbors of a node
    #[inline]
    pub fn neighbors(&self, node_id: u64) -> PyResult<Vec<u64>> {
        self.adjacency_list.get(&node_id).cloned().ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!("Node {} does not exist", node_id))
        })
    }

    /// Check if the graph is directed
    #[getter]
    pub fn is_directed(&self) -> bool {
        self.directed
    }

    /// Check if the graph is weighted
    #[getter]
    pub fn is_weighted(&self) -> bool {
        self.weighted
    }

    /// Record the attributes that hold the graph's time, for `Graph.set_time()`, reading and
    /// checking every edge's and node's time. Returns the untimed edges' IDs (in increasing
    /// order), the number of edges with an end, the number of nodes with a declared start and
    /// the number of edges outside an end's lifetime. With `order`, the times are those
    /// stages; with `edge_time_from` (`"source"`, `"target"` or `"later"`), each edge is
    /// dated by its ends' starts; with `raise_violations`, an edge outside an end's lifetime
    /// is an error, now and on later writes; with `from_beginning`, a node's start that isn't
    /// declared is the beginning rather than its first edge's. `end_inclusive` makes ends
    /// inclusive (by a unit, or by `end_length` microseconds), an end equal to `open_end`
    /// leaves its span open, and `untimed_always` has the untimed edges present at every time.
    /// Also returns warnings about the times, for Python to issue.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(name = "_set_time", signature = (start, end=None, transit=false, node_time=None,
        node_end=None, order=None, edge_time_from=None, raise_violations=false,
        from_beginning=false, end_inclusive=None, end_length=None, open_end=None,
        untimed_always=false, require_timed=true))]
    fn py_set_time(
        &mut self,
        py: Python,
        start: String,
        end: Option<String>,
        transit: bool,
        node_time: Option<String>,
        node_end: Option<String>,
        order: Option<Vec<String>>,
        edge_time_from: Option<String>,
        raise_violations: bool,
        from_beginning: bool,
        end_inclusive: Option<bool>,
        end_length: Option<i64>,
        open_end: Option<Py<PyAny>>,
        untimed_always: bool,
        require_timed: bool,
    ) -> PyResult<TimeCounts> {
        let derive = edge_time_from.as_deref().map(Derive::parse).transpose()?;
        let inclusive = match (end_length, end_inclusive) {
            (Some(us), _) => Some(Inclusive::Length(us)),
            (None, Some(true)) => Some(Inclusive::Unit),
            (None, Some(false)) => Some(Inclusive::No),
            (None, None) => None,
        };
        let spec = TimeSpec {
            start,
            end,
            transit,
            node_time,
            node_end,
            order,
            derive,
            raise_violations,
            from_beginning,
            inclusive,
            open_end,
            untimed_always,
        };
        self.set_time_config(py, spec, require_timed)
    }

    /// Warnings about the times of the edges and nodes added since `_addition_mark()` returned
    /// `mark` (see `time_notes()`), with `range` also about new edges' times far outside the
    /// rest's, for Python to issue
    #[pyo3(name = "_time_notes")]
    fn py_time_notes(
        &self,
        py: Python,
        mark: (usize, usize, u64, u64),
        range: bool,
    ) -> PyResult<Vec<String>> {
        if self.time.is_none() {
            return Ok(Vec::new());
        }
        let added = self.edge_creation_order.len().saturating_sub(mark.1);
        let edges_from = self.edges.len().saturating_sub(added);
        let nodes = self.node_creation_order.get(mark.0..).unwrap_or(&[]);
        self.time_notes(py, edges_from, nodes, range)
    }

    /// The edges outside an end's declared lifetime, as `(edge ID, ends)` in ID order (see
    /// `violations()`)
    #[pyo3(name = "_time_violations")]
    fn py_time_violations(&self) -> PyResult<Vec<(u64, u8)>> {
        self.violations()
    }

    /// Remove the graph's time
    #[pyo3(name = "_clear_time")]
    fn py_clear_time(&mut self) {
        self.remove_time();
    }

    /// The graph's time configuration as a dict, or `None` (see `time_config_dict()`)
    #[pyo3(name = "_time_config")]
    fn py_time_config<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.time_config_dict(py)
    }

    /// The timed edges' IDs, sources, targets, starts and ends (see `timed_edges()`)
    #[pyo3(name = "_time_edges")]
    fn py_time_edges(&self, py: Python) -> PyResult<TimedEdges> {
        self.timed_edges(py)
    }

    /// The IDs of the edges without time, in increasing order
    #[pyo3(name = "_untimed_edges")]
    fn py_untimed_edges(&self) -> PyResult<Vec<u64>> {
        self.untimed_edges()
    }

    /// The nodes' IDs, starts and ends, and the number with a declared start (see
    /// `lifetime_values()`)
    #[pyo3(name = "_node_lifetimes")]
    fn py_node_lifetimes(&self, py: Python) -> PyResult<Lifetimes> {
        self.lifetime_values(py)
    }

    /// The graph in a window of time (see `view_in_time()`)
    #[pyo3(name = "_time_view", signature = (lo=None, hi=None, closed="left", nodes="active"))]
    fn py_time_view(
        &self,
        py: Python,
        lo: Option<&Bound<'_, PyAny>>,
        hi: Option<&Bound<'_, PyAny>>,
        closed: &str,
        nodes: &str,
    ) -> PyResult<Graph> {
        self.view_in_time(py, lo, hi, closed, nodes)
    }

    /// The graph with every node and the edges `ids` (see `view_of_edges()`)
    #[pyo3(name = "_edges_view")]
    fn py_edges_view(&self, ids: Vec<u64>) -> PyResult<Graph> {
        self.view_of_edges(ids)
    }

    /// The counts of the 36 motifs of three edges, in a 6 × 6 grid (see `time_motif_counts()`)
    #[pyo3(name = "_time_motif_counts", signature = (delta=None))]
    fn py_time_motif_counts(&self, delta: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<i64>>> {
        self.time_motif_counts(delta)
    }

    /// The instances of a pattern of edges in order of time (see `time_motifs()`)
    #[pyo3(name = "_time_motifs", signature = (pattern, nodes, delta=None, limit=None))]
    fn py_time_motifs(
        &self,
        py: Python,
        pattern: Vec<(u32, u32)>,
        nodes: usize,
        delta: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
    ) -> PyResult<MotifRows> {
        self.time_motifs(py, pattern, nodes, delta, limit)
    }

    /// The simple cycles of edges in order of time (see `time_cycles()`)
    #[pyo3(name = "_time_cycles", signature = (delta=None, max_length=None, limit=None))]
    fn py_time_cycles(
        &self,
        py: Python,
        delta: Option<&Bound<'_, PyAny>>,
        max_length: Option<usize>,
        limit: Option<usize>,
    ) -> PyResult<CycleRows> {
        self.time_cycles(py, delta, max_length, limit)
    }

    /// The earliest arrival at each node from `node`, or the latest departure from each node to
    /// it (see `time_journeys()`)
    #[pyo3(
        name = "_time_journeys",
        signature = (
            node, forward, start=None, deadline=None, strict=true, min_wait=None, max_wait=None,
            respect_nodes=true
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn py_time_journeys(
        &self,
        py: Python,
        node: u64,
        forward: bool,
        start: Option<&Bound<'_, PyAny>>,
        deadline: Option<&Bound<'_, PyAny>>,
        strict: bool,
        min_wait: Option<&Bound<'_, PyAny>>,
        max_wait: Option<&Bound<'_, PyAny>>,
        respect_nodes: bool,
    ) -> PyResult<JourneyRows> {
        self.time_journeys(
            py,
            node,
            forward,
            start,
            deadline,
            strict,
            min_wait,
            max_wait,
            respect_nodes,
        )
    }

    /// One journey from `source` to `target` (see `time_journey()`)
    #[pyo3(
        name = "_time_journey",
        signature = (
            source, target, objective="earliest", start=None, deadline=None, strict=true,
            min_wait=None, max_wait=None, respect_nodes=true
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn py_time_journey(
        &self,
        py: Python,
        source: u64,
        target: u64,
        objective: &str,
        start: Option<&Bound<'_, PyAny>>,
        deadline: Option<&Bound<'_, PyAny>>,
        strict: bool,
        min_wait: Option<&Bound<'_, PyAny>>,
        max_wait: Option<&Bound<'_, PyAny>>,
        respect_nodes: bool,
    ) -> PyResult<JourneyHops> {
        self.time_journey(
            py,
            source,
            target,
            objective,
            start,
            deadline,
            strict,
            min_wait,
            max_wait,
            respect_nodes,
        )
    }

    /// Get all node IDs
    pub fn get_node_ids(&self) -> Vec<u64> {
        self.nodes.keys().copied().collect()
    }

    /// Get all edges as (id, source, target) tuples
    pub fn edges(&self) -> Vec<(u64, u64, u64)> {
        self.edges
            .iter()
            .map(|e| (e.id, e.source, e.target))
            .collect()
    }

    /// Get all edges as (id, source, target, weight) tuples, for bulk export
    #[pyo3(name = "_weighted_edges")]
    pub fn weighted_edges(&self) -> Vec<(u64, u64, u64, Option<f64>)> {
        self.edges
            .iter()
            .map(|e| (e.id, e.source, e.target, e.weight))
            .collect()
    }

    /// Get edges as "source->target" or "source--target" strings
    ///
    /// Returns edge definitions.
    /// For directed graphs: "A->B"
    /// For undirected graphs: "A--B"
    pub fn get_edges(&self) -> Vec<String> {
        let separator = if self.directed { "->" } else { "--" };
        self.edges
            .iter()
            .map(|e| format!("{}{}{}", e.source, separator, e.target))
            .collect()
    }

    /// Get all edge IDs
    pub fn edge_ids(&self) -> Vec<u64> {
        self.edges.iter().map(|e| e.id).collect()
    }

    /// Get edge by ID
    pub fn get_edge_by_id(&self, edge_id: u64) -> Option<(u64, u64)> {
        let edge = &self.edges[self.edge_position(edge_id)?];
        Some((edge.source, edge.target))
    }

    /// Check if an edge exists by ID
    #[inline]
    pub fn has_edge_id(&self, edge_id: u64) -> bool {
        self.edge_position(edge_id).is_some()
    }

    /// Find edge IDs by from/to node IDs
    /// Returns all matching edges (supports multi-edges)
    pub fn find_edge_ids(&self, from: u64, to: u64) -> Vec<u64> {
        // Positions of edges stored as from -> to (and, for undirected graphs, to -> from),
        // from the edge index; sorted so IDs come back in edge-list order as before
        let index = self.edge_index();
        let mut positions: Vec<usize> = index
            .positions_by_pair
            .get(&(from, to))
            .cloned()
            .unwrap_or_default();
        if !self.directed && from != to {
            if let Some(reverse) = index.positions_by_pair.get(&(to, from)) {
                positions.extend_from_slice(reverse);
            }
        }
        positions.sort_unstable();
        positions.into_iter().map(|p| self.edges[p].id).collect()
    }

    /// Get weight of edge between two nodes (for internal use in algorithms)
    #[inline]
    pub(crate) fn get_edge_weight(&self, from: u64, to: u64) -> f64 {
        // Cost of stepping from `from` to `to`: the cheapest of the edges joining them (an
        // undirected edge stored the other way round counts too). A missing edge or weight
        // counts as 1.0.
        self.edge_index()
            .weight_by_pair
            .get(&(from, to))
            .copied()
            .unwrap_or(1.0)
    }

    /// The adjacency lists: for each node, the far end of every edge leaving it, once per edge
    /// (on an undirected graph each edge leaves both of its ends)
    pub(crate) fn adjacency(&self) -> &FxHashMap<u64, Vec<u64>> {
        &self.adjacency_list
    }

    /// The step costs of `get_edge_weight()` and each node's distinct predecessors, if the edge
    /// index has already been built (building it costs more than one search between two nodes)
    pub(crate) fn built_step_index(
        &self,
    ) -> Option<(&FxHashMap<(u64, u64), f64>, &FxHashMap<u64, Vec<u64>>)> {
        self.edge_index
            .get()
            .map(|index| (&index.weight_by_pair, &index.predecessors))
    }

    /// Combined strength of the tie from `from` to `to`: the sum of the weights of all edges
    /// joining them (parallel edges add up; undirected edges count in either orientation).
    /// 0.0 if there is no such edge.
    pub(crate) fn get_total_edge_weight(&self, from: u64, to: u64) -> f64 {
        self.edge_index()
            .total_weight_by_pair
            .get(&(from, to))
            .copied()
            .unwrap_or(0.0)
    }

    /// Delete edge by ID
    pub fn delete_edge_by_id(&mut self, edge_id: u64) -> PyResult<()> {
        let edge_idx = self.edges.iter().position(|e| e.id == edge_id);

        if let Some(idx) = edge_idx {
            let edge = &self.edges[idx];

            // Remove from adjacency list
            if let Some(neighbors) = self.adjacency_list.get_mut(&edge.source) {
                if let Some(pos) = neighbors.iter().position(|n| n == &edge.target) {
                    neighbors.remove(pos);
                }
            }

            if !self.directed {
                if let Some(neighbors) = self.adjacency_list.get_mut(&edge.target) {
                    if let Some(pos) = neighbors.iter().position(|n| n == &edge.source) {
                        neighbors.remove(pos);
                    }
                }
            }

            self.edges.remove(idx);
            self.invalidate_edge_index();

            // Remove from selection if selected
            self.selected_edges.remove(&edge_id);

            Ok(())
        } else {
            Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Edge with ID {} does not exist",
                edge_id
            )))
        }
    }

    /// Delete a node and all its incident edges
    pub fn delete_node(&mut self, node_id: u64) -> PyResult<()> {
        let node = self.nodes.remove(&node_id).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!("Node {} does not exist", node_id))
        })?;

        // Remove from label index if it has a label
        if let Some(ref label) = node.label {
            self.node_labels.remove(label);
        }

        // Add to tombstones
        self.deleted_node_ids.insert(node_id);

        // Remove from adjacency list
        self.adjacency_list.remove(&node_id);

        // Remove the deleted node from all other nodes' adjacency lists
        for neighbors in self.adjacency_list.values_mut() {
            neighbors.retain(|&n| n != node_id);
        }

        // Remove all incident edges, dropping them from the edge selection too
        let selected_edges = &mut self.selected_edges;
        self.edges.retain(|e| {
            let incident = e.source == node_id || e.target == node_id;
            if incident {
                selected_edges.remove(&e.id);
            }
            !incident
        });
        self.invalidate_edge_index();

        // Clean up selection state
        self.selected_nodes.remove(&node_id);

        Ok(())
    }

    /// Delete these nodes and all their incident edges in one O(V + E) pass, leaving the graph
    /// as calling `delete_node()` on each in turn would (IDs that aren't nodes are skipped)
    pub fn delete_nodes(&mut self, node_ids: Vec<u64>) {
        let mut gone: FxHashSet<u64> = FxHashSet::default();
        for node_id in node_ids {
            if let Some(node) = self.nodes.remove(&node_id) {
                if let Some(ref label) = node.label {
                    self.node_labels.remove(label);
                }
                self.deleted_node_ids.insert(node_id);
                self.adjacency_list.remove(&node_id);
                self.selected_nodes.remove(&node_id);
                gone.insert(node_id);
            }
        }
        if gone.is_empty() {
            return;
        }
        for neighbors in self.adjacency_list.values_mut() {
            neighbors.retain(|n| !gone.contains(n));
        }
        let selected_edges = &mut self.selected_edges;
        self.edges.retain(|e| {
            let incident = gone.contains(&e.source) || gone.contains(&e.target);
            if incident {
                selected_edges.remove(&e.id);
            }
            !incident
        });
        self.invalidate_edge_index();
    }

    /// Delete the edges with these IDs in one O(V + E) pass, leaving the graph as calling
    /// `delete_edge_by_id()` on each in turn would: each edge takes one adjacency entry from
    /// each end (IDs that aren't edges are skipped)
    pub fn delete_edges_by_ids(&mut self, edge_ids: Vec<u64>) {
        let ids: FxHashSet<u64> = edge_ids.into_iter().collect();
        if ids.is_empty() {
            return;
        }
        // How many entries for each neighbor to take from each node's adjacency list
        let mut take: FxHashMap<u64, FxHashMap<u64, usize>> = FxHashMap::default();
        let directed = self.directed;
        let selected_edges = &mut self.selected_edges;
        self.edges.retain(|e| {
            if !ids.contains(&e.id) {
                return true;
            }
            *take
                .entry(e.source)
                .or_default()
                .entry(e.target)
                .or_default() += 1;
            if !directed {
                *take
                    .entry(e.target)
                    .or_default()
                    .entry(e.source)
                    .or_default() += 1;
            }
            selected_edges.remove(&e.id);
            false
        });
        if take.is_empty() {
            return;
        }
        for (node_id, mut counts) in take {
            if let Some(neighbors) = self.adjacency_list.get_mut(&node_id) {
                neighbors.retain(|n| match counts.get_mut(n) {
                    Some(c) if *c > 0 => {
                        *c -= 1;
                        false
                    }
                    _ => true,
                });
            }
        }
        self.invalidate_edge_index();
    }

    /// Set or update an attribute on a node
    pub fn set_node_attr(
        &mut self,
        py: Python,
        node_id: u64,
        key: &str,
        value: PyObject,
    ) -> PyResult<()> {
        if !self.nodes.contains_key(&node_id) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node '{}' does not exist",
                node_id
            )));
        }
        self.write_node_attr(py, node_id, key, value, true)
    }

    /// Set the attribute `key` of each of `node_ids` to the matching value of `values`, all
    /// checked first, so that a missing node or a value that isn't a time (where `key` holds
    /// one) leaves every node as it was
    pub fn set_node_attr_many(
        &mut self,
        py: Python,
        key: &str,
        node_ids: Vec<u64>,
        values: Vec<PyObject>,
    ) -> PyResult<()> {
        if node_ids.len() != values.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{} node IDs but {} values",
                node_ids.len(),
                values.len()
            )));
        }
        if let Some(id) = node_ids.iter().find(|id| !self.nodes.contains_key(id)) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node '{}' does not exist",
                id
            )));
        }
        // Checked as a whole, since under edge_time_from= a lifetime can depend on another
        self.check_node_times(py, key, &node_ids, &values)?;
        for (id, value) in node_ids.into_iter().zip(values) {
            self.write_node_attr(py, id, key, value, false)?;
        }
        Ok(())
    }

    /// The attribute `key` of each node that has it, as `(node ID, value)` in ID order: one
    /// call for a pass over every node, without the copy of each node that `get_node()` makes
    pub fn node_attr_values(&self, py: Python, key: &str) -> PyResult<Vec<(u64, PyObject)>> {
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let mut values = Vec::new();
        for id in ids {
            if let Some(attrs) = &self.nodes[&id].attributes {
                if let Some(value) = attrs.bind(py).get_item(key)? {
                    values.push((id, value.unbind()));
                }
            }
        }
        Ok(values)
    }

    /// Set or update an attribute on an edge (including weight)
    pub fn set_edge_attr(
        &mut self,
        py: Python,
        edge_id: u64,
        key: &str,
        value: PyObject,
    ) -> PyResult<()> {
        // Found by the index rather than a scan of the edges, which made setting attributes on
        // many edges of a large graph (as an upsert does) quadratic
        let position = self
            .edge_index()
            .position_by_id
            .get(&edge_id)
            .copied()
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!(
                    "Edge with ID {} does not exist",
                    edge_id
                ))
            })?;
        // A new time and key are checked before anything changes
        let (time, rekey) = match key {
            "weight" => (None, None),
            _ => (
                self.edge_time_for_set(py, position, key, value.bind(py))?,
                self.key_for_set(py, position, key, value.bind(py))?,
            ),
        };
        self.write_edge_attr(py, position, key, value, time)?;
        self.rekey(rekey.into_iter().collect());
        Ok(())
    }

    /// Set the attribute `key` of each of `edge_ids` to the matching value of `values`, all
    /// checked first, so that a missing edge, a bad weight or a value that isn't a time (where
    /// `key` holds one) leaves every edge as it was
    pub fn set_edge_attr_many(
        &mut self,
        py: Python,
        key: &str,
        edge_ids: Vec<u64>,
        values: Vec<PyObject>,
    ) -> PyResult<()> {
        if edge_ids.len() != values.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{} edge IDs but {} values",
                edge_ids.len(),
                values.len()
            )));
        }
        let index = self.edge_index();
        let positions = edge_ids
            .iter()
            .map(|id| {
                index.position_by_id.get(id).copied().ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!(
                        "Edge with ID {} does not exist",
                        id
                    ))
                })
            })
            .collect::<PyResult<Vec<usize>>>()?;
        let mut rekey = Vec::new();
        if key == "weight" {
            for value in &values {
                weight_value(value.bind(py))?;
            }
        } else {
            self.check_edge_times(py, key, &positions, &values)?;
            // Checked as a whole, so that edges can trade keys
            rekey = self.keys_for_set_many(py, key, &positions, &values)?;
        }
        for (position, value) in positions.into_iter().zip(values) {
            let time = match key {
                "weight" => None,
                _ => self.edge_time_for_set(py, position, key, value.bind(py))?,
            };
            self.write_edge_attr(py, position, key, value, time)?;
        }
        self.rekey(rekey);
        Ok(())
    }

    /// Write several attributes of each of several edges at once: `edits` holds an edge's ID
    /// and a dict of the attributes to write (`"weight"` for its weight), each edge listed
    /// once. All are checked first, so that a missing edge, a bad weight, a value that isn't
    /// a time or a duplicate edge key leaves every edge as it was. An edge's time is read
    /// from all its new values at once, so an edit can move a span (its start past its old
    /// end, say).
    #[pyo3(name = "_update_edges")]
    fn py_update_edges(
        &mut self,
        py: Python,
        edits: Vec<(u64, Bound<'_, PyDict>)>,
    ) -> PyResult<()> {
        self.update_edges(py, edits)
    }

    /// `_update_edges()` for nodes: `edits` holds a node's ID and a dict of the attributes to
    /// write, each node listed once
    #[pyo3(name = "_update_nodes")]
    fn py_update_nodes(
        &mut self,
        py: Python,
        edits: Vec<(u64, Bound<'_, PyDict>)>,
    ) -> PyResult<()> {
        self.update_nodes(py, edits)
    }

    /// Every edge's ID, source, target, start and end keys, and the values of the attributes
    /// `names` (`"weight"` for its weight), in the order they're stored, for syncing
    #[pyo3(name = "_edge_state")]
    fn py_edge_state(&self, py: Python, names: Vec<String>) -> PyResult<EdgeState> {
        self.edge_state(py, &names)
    }

    /// Copies of the attribute dicts of the edges with these IDs, with their weights
    #[pyo3(name = "_edge_attr_dicts")]
    #[allow(clippy::type_complexity)]
    fn py_edge_attr_dicts<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<u64>,
    ) -> PyResult<Vec<(Option<Bound<'py, PyDict>>, Option<f64>)>> {
        self.edge_attr_dicts(py, &ids)
    }

    /// Copies of the attribute dicts of the nodes with these IDs, with their gaps
    #[pyo3(name = "_node_attr_dicts")]
    #[allow(clippy::type_complexity)]
    fn py_node_attr_dicts<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<u64>,
    ) -> PyResult<Vec<(Option<Bound<'py, PyDict>>, Vec<(i64, i64)>)>> {
        self.node_attr_dicts(py, &ids)
    }

    /// Give edges and nodes back the attribute dicts (and weights, or gaps) they had, as
    /// `_edge_attr_dicts()` and `_node_attr_dicts()` gave them, with no checks: for undoing a
    /// sync, which only put back what was there
    #[pyo3(name = "_restore_attrs")]
    #[allow(clippy::type_complexity)]
    fn py_restore_attrs(
        &mut self,
        py: Python,
        edges: Vec<(u64, Option<Bound<'_, PyDict>>, Option<f64>)>,
        nodes: Vec<(u64, Option<Bound<'_, PyDict>>, Vec<(i64, i64)>)>,
    ) -> PyResult<()> {
        self.restore_attrs(py, edges, nodes)
    }

    /// Take out the edges with these IDs, keeping them to be put back where they were by
    /// `_restore_edges()`
    #[pyo3(name = "_take_edges")]
    fn py_take_edges(&mut self, ids: Vec<u64>) -> KeptEdges {
        self.take_edges(&ids.into_iter().collect())
    }

    /// Put back the edges `_take_edges()` took out, once what was added since is discarded
    #[pyo3(name = "_restore_edges")]
    fn py_restore_edges(&mut self, py: Python, mut kept: PyRefMut<'_, KeptEdges>) -> PyResult<()> {
        self.restore_edges(py, &mut kept)
    }

    /// Take out the nodes with these IDs, which have no edges left, keeping them to be put
    /// back by `_restore_nodes()`
    #[pyo3(name = "_take_nodes")]
    fn py_take_nodes(&mut self, ids: Vec<u64>) -> PyResult<KeptNodes> {
        self.take_nodes(&ids)
    }

    /// Put back the nodes `_take_nodes()` took out (before the edges taken out with them)
    #[pyo3(name = "_restore_nodes")]
    fn py_restore_nodes(&mut self, mut kept: PyRefMut<'_, KeptNodes>) {
        self.restore_nodes(&mut kept)
    }

    /// The keys of `values`, times of the graph's type, as starts are stored (see
    /// `time_keys()`)
    #[pyo3(name = "_time_keys")]
    fn py_time_keys(
        &self,
        py: Python,
        values: Vec<Bound<'_, PyAny>>,
        what: &str,
    ) -> PyResult<Vec<Option<i64>>> {
        self.time_keys(py, values, what)
    }

    /// Every node's ID, declared start and end as keys, and gaps, in ID order
    #[pyo3(name = "_node_time_keys")]
    fn py_node_time_keys(&self) -> PyResult<NodeKeys> {
        self.node_time_keys()
    }

    /// Give nodes the gaps listed, keys of the graph's type
    #[pyo3(name = "_set_node_gaps")]
    fn py_set_node_gaps(&mut self, gaps: Vec<(u64, Vec<(i64, i64)>)>) {
        self.set_node_gaps(gaps)
    }

    /// The spans of the nodes' lifetimes (see `node_spans()`)
    #[pyo3(name = "_node_spans")]
    fn py_node_spans(&self, py: Python) -> PyResult<NodeSpans> {
        self.node_spans(py)
    }

    /// Give the graph the edge key `columns`, edge attributes or `"source"` and `"target"`
    /// (or none, with `None`), raising if two edges have one value of it
    #[pyo3(name = "_set_edge_key", signature = (columns))]
    fn py_set_edge_key(&mut self, py: Python, columns: Option<Vec<String>>) -> PyResult<()> {
        self.set_edge_key(py, columns)
    }

    /// The graph's edge key's columns, or `None`
    #[pyo3(name = "_edge_key")]
    fn py_edge_key(&self) -> Option<Vec<String>> {
        self.edge_key_columns()
    }

    /// For each row of `columns` (one for each of the edge key's, with node IDs for the
    /// `source` and `target`, and `None` where the row has no value): the ID of the edge with
    /// the row's key, and the index of the first row before it with the same key
    #[pyo3(name = "_edge_ids_for_keys")]
    #[allow(clippy::type_complexity)]
    fn py_edge_ids_for_keys(
        &self,
        py: Python,
        columns: Vec<Vec<PyObject>>,
    ) -> PyResult<(Vec<Option<u64>>, Vec<Option<usize>>)> {
        self.edge_ids_for_keys(py, columns)
    }

    /// Reverse the direction of an edge (directed graphs only)
    pub fn reverse_edge_direction(&mut self, edge_id: u64) -> PyResult<()> {
        if !self.directed {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot reverse edge direction in undirected graph",
            ));
        }

        let position = self
            .edges
            .iter()
            .position(|e| e.id == edge_id)
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!(
                    "Edge with ID {} does not exist",
                    edge_id
                ))
            })?;
        // A key holding the ends is checked before anything changes
        let rekey = Python::with_gil(|py| self.key_for_reversal(py, position))?;
        // Endpoints change; the index is rebuilt on next use
        self.invalidate_edge_index();

        // Swap source and target
        let edge = &mut self.edges[position];
        std::mem::swap(&mut edge.source, &mut edge.target);
        // Under edge_time_from=, the edge is dated again
        if let Err(err) = Python::with_gil(|py| self.after_reversal(py, position)) {
            let edge = &mut self.edges[position];
            std::mem::swap(&mut edge.source, &mut edge.target);
            return Err(err);
        }
        self.rekey(rekey.into_iter().collect());
        let edge = &self.edges[position];

        // Update adjacency list
        // Remove old direction
        if let Some(neighbors) = self.adjacency_list.get_mut(&edge.target) {
            neighbors.retain(|n| n != &edge.source);
        }

        // Add new direction
        self.adjacency_list
            .entry(edge.source)
            .or_default()
            .push(edge.target);

        Ok(())
    }

    // ========== Selection Methods ==========

    /// Select nodes by their IDs
    #[inline]
    pub fn select_nodes_by_id(&mut self, node_ids: Vec<u64>) -> PyResult<()> {
        // Check every ID before selecting any, so a bad ID leaves the selection unchanged
        if let Some(missing) = node_ids.iter().find(|id| !self.nodes.contains_key(id)) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Node {} does not exist",
                missing
            )));
        }
        self.selected_edges.clear();
        self.selected_nodes.extend(node_ids);
        Ok(())
    }

    /// Select edges by their IDs
    #[inline]
    pub fn select_edges_by_id(&mut self, edge_ids: Vec<u64>) -> PyResult<()> {
        // Check every ID before selecting any, so a bad ID leaves the selection unchanged
        let existing: FxHashSet<u64> = self.edges.iter().map(|e| e.id).collect();
        if let Some(missing) = edge_ids.iter().find(|id| !existing.contains(id)) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "Edge with ID {} does not exist",
                missing
            )));
        }
        self.selected_nodes.clear();
        self.selected_edges.extend(edge_ids);
        Ok(())
    }

    /// Select edges connected to specified nodes
    #[inline]
    pub fn select_edges_by_node_id(&mut self, node_ids: Vec<u64>) -> PyResult<()> {
        let mut node_set = FxHashSet::with_capacity_and_hasher(node_ids.len(), Default::default());
        node_set.extend(node_ids);

        self.selected_nodes.clear();
        let mut edge_ids = Vec::new();
        for &node_id in &node_set {
            edge_ids.extend(self.incident_edge_ids(node_id, true, true));
        }
        self.selected_edges.extend(edge_ids);
        Ok(())
    }

    /// Select nodes by degree criteria
    #[inline]
    #[pyo3(signature = (min_degree=None, max_degree=None, degree_type="total"))]
    pub fn select_nodes_by_degree(
        &mut self,
        min_degree: Option<usize>,
        max_degree: Option<usize>,
        degree_type: &str,
    ) -> PyResult<()> {
        if !matches!(degree_type, "in" | "out" | "total") {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid degree_type '{}'. Must be 'in', 'out', or 'total'",
                degree_type
            )));
        }
        let degrees = self.degrees_by_type(degree_type);
        let node_ids: Vec<u64> = self.nodes.keys().copied().collect();
        self.selected_edges.clear();
        for node_id in node_ids {
            let degree = degrees.get(&node_id).copied().unwrap_or(0);

            let matches = match (min_degree, max_degree) {
                (Some(min), Some(max)) => degree >= min && degree <= max,
                (Some(min), None) => degree >= min,
                (None, Some(max)) => degree <= max,
                (None, None) => true,
            };

            if matches {
                self.selected_nodes.insert(node_id);
            }
        }
        Ok(())
    }

    /// Degree of every node in one pass: `"in"`, `"out"`, or `"total"` (in + out on directed
    /// graphs, as in `get_degree()`). On undirected graphs all three are the adjacency length
    fn degrees_by_type(&self, degree_type: &str) -> FxHashMap<u64, usize> {
        let mut degrees: FxHashMap<u64, usize> =
            FxHashMap::with_capacity_and_hasher(self.nodes.len(), Default::default());
        let count_out = !self.directed || degree_type != "in";
        let count_in = self.directed && degree_type != "out";
        for &node_id in self.nodes.keys() {
            degrees.insert(node_id, if count_out { self.degree(node_id) } else { 0 });
        }
        if count_in {
            for (&node_id, &d) in &self.edge_index().in_degree {
                *degrees.entry(node_id).or_insert(0) += d;
            }
        }
        degrees
    }

    /// Get the degree of a node (total neighbors)
    #[inline]
    fn degree(&self, node_id: u64) -> usize {
        self.adjacency_list
            .get(&node_id)
            .map(|v| v.len())
            .unwrap_or(0)
    }

    /// Get in-degree of a node (for directed graphs)
    #[inline]
    fn in_degree(&self, node_id: u64) -> usize {
        self.get_in_degree(node_id)
    }

    /// Get out-degree of a node (for directed graphs)
    #[inline]
    fn out_degree(&self, node_id: u64) -> usize {
        self.get_out_degree(node_id)
    }

    /// Deselect specific nodes
    #[inline]
    pub fn deselect_nodes(&mut self, node_ids: Vec<u64>) -> PyResult<()> {
        for node_id in node_ids {
            self.selected_nodes.remove(&node_id);
        }
        Ok(())
    }

    /// Deselect specific edges
    #[inline]
    pub fn deselect_edges(&mut self, edge_ids: Vec<u64>) -> PyResult<()> {
        for edge_id in edge_ids {
            self.selected_edges.remove(&edge_id);
        }
        Ok(())
    }

    /// Clear all selections
    ///
    /// The graph holds one kind of selection at a time: every method that adds nodes to the
    /// selection first clears the edge selection, and vice versa.
    #[inline]
    pub fn clear_selection(&mut self) -> PyResult<()> {
        self.selected_nodes.clear();
        self.selected_edges.clear();
        Ok(())
    }

    /// Invert node selection
    #[inline]
    pub fn invert_node_selection(&mut self) -> PyResult<()> {
        let n = self.nodes.len();
        let mut all_nodes = FxHashSet::with_capacity_and_hasher(n, Default::default());
        all_nodes.extend(self.nodes.keys().copied());
        self.selected_nodes = all_nodes
            .difference(&self.selected_nodes)
            .copied()
            .collect();
        self.selected_edges.clear();
        Ok(())
    }

    /// Invert edge selection
    #[inline]
    pub fn invert_edge_selection(&mut self) -> PyResult<()> {
        let n = self.edges.len();
        let mut all_edges = FxHashSet::with_capacity_and_hasher(n, Default::default());
        all_edges.extend(self.edges.iter().map(|e| e.id));
        self.selected_edges = all_edges
            .difference(&self.selected_edges)
            .cloned()
            .collect();
        self.selected_nodes.clear();
        Ok(())
    }

    /// Get currently selected node IDs
    #[inline]
    pub fn get_selected_node_ids(&self) -> Vec<u64> {
        self.selected_nodes.iter().copied().collect()
    }

    /// Get currently selected edge IDs
    #[inline]
    pub fn get_selected_edge_ids(&self) -> Vec<u64> {
        self.selected_edges.iter().cloned().collect()
    }

    /// Get count of selected nodes
    #[inline]
    pub fn count_selected_nodes(&self) -> usize {
        self.selected_nodes.len()
    }

    /// Get count of selected edges
    #[inline]
    pub fn count_selected_edges(&self) -> usize {
        self.selected_edges.len()
    }

    /// Select nodes using a Python callable/predicate function
    /// The predicate receives a Node object and should return True/False
    #[inline]
    pub fn select_nodes(&mut self, py: Python, predicate: PyObject) -> PyResult<()> {
        self.selected_edges.clear();
        for (&node_id, node) in &self.nodes {
            // Call the predicate with the node
            let result = predicate.call1(py, (node.clone(),))?;
            let matches: bool = result.extract(py)?;

            if matches {
                self.selected_nodes.insert(node_id);
            }
        }
        Ok(())
    }

    /// Select edges using a Python callable/predicate function
    /// The predicate receives an Edge object and should return True/False
    #[inline]
    pub fn select_edges(&mut self, py: Python, predicate: PyObject) -> PyResult<()> {
        self.selected_nodes.clear();
        for edge in &self.edges {
            // Call the predicate with the edge
            let result = predicate.call1(py, (edge.clone(),))?;
            let matches: bool = result.extract(py)?;

            if matches {
                self.selected_edges.insert(edge.id);
            }
        }
        Ok(())
    }

    /// Get a node object by ID (for use with selection predicates)
    #[inline]
    pub fn get_node(&self, node_id: u64) -> Option<Node> {
        self.nodes.get(&node_id).cloned()
    }

    /// Get an edge object by ID (for use with selection predicates)
    pub fn get_edge(&self, edge_id: u64) -> Option<Edge> {
        let position = *self.edge_index().position_by_id.get(&edge_id)?;
        self.edges.get(position).cloned()
    }

    /// Select the last N nodes that were created
    #[pyo3(signature = (n))]
    pub fn select_last_nodes_created(&mut self, n: usize) -> PyResult<()> {
        let order = self.live_node_creation_order();
        let start_idx = order.len().saturating_sub(n);

        self.selected_edges.clear();
        for &node_id in &order[start_idx..] {
            self.selected_nodes.insert(node_id);
        }
        Ok(())
    }

    /// Select the last N edges that were created
    #[pyo3(signature = (n))]
    pub fn select_last_edges_created(&mut self, n: usize) -> PyResult<()> {
        let order = self.live_edge_creation_order();
        let start_idx = order.len().saturating_sub(n);

        self.selected_nodes.clear();
        for &edge_id in &order[start_idx..] {
            self.selected_edges.insert(edge_id);
        }
        Ok(())
    }

    /// Get the creation order of all nodes
    pub fn get_node_creation_order(&self) -> Vec<u64> {
        self.live_node_creation_order()
    }

    /// Get the creation order of all edges
    pub fn get_edge_creation_order(&self) -> Vec<u64> {
        self.live_edge_creation_order()
    }

    /// Select nodes in the K-hop neighborhood of specified nodes
    #[pyo3(signature = (node_ids, k=1, mode="out"))]
    #[inline]
    pub fn select_nodes_in_neighborhood(
        &mut self,
        node_ids: Vec<u64>,
        k: usize,
        mode: &str,
    ) -> PyResult<()> {
        // Validate mode
        if mode != "out" && mode != "in" && mode != "all" {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mode must be 'out', 'in', or 'all'",
            ));
        }

        // For undirected graphs, always use "all" mode
        let effective_mode = if !self.directed { "all" } else { mode };

        // Use BFS to find all nodes within k hops
        let n = self.num_nodes();
        let mut visited = FxHashSet::with_capacity_and_hasher(n, Default::default());
        let mut current_level =
            FxHashSet::with_capacity_and_hasher(node_ids.len(), Default::default());

        // Initialize with seed nodes
        for node_id in node_ids {
            if !self.nodes.contains_key(&node_id) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node {} does not exist",
                    node_id
                )));
            }
            current_level.insert(node_id);
        }

        // BFS for k hops
        for _ in 0..k {
            let mut next_level = FxHashSet::with_capacity_and_hasher(n, Default::default());

            for &node_id in &current_level {
                visited.insert(node_id);

                // Get neighbors based on mode
                match effective_mode {
                    "out" => {
                        // Outgoing neighbors
                        if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                            for &neighbor in neighbors {
                                if !visited.contains(&neighbor) {
                                    next_level.insert(neighbor);
                                }
                            }
                        }
                    }
                    "in" => {
                        // Incoming neighbors, from the edge index
                        for &(_, source) in self.in_pairs(node_id) {
                            if !visited.contains(&source) {
                                next_level.insert(source);
                            }
                        }
                    }
                    "all" => {
                        // Outgoing neighbors from adjacency list
                        if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                            for &neighbor in neighbors {
                                if !visited.contains(&neighbor) {
                                    next_level.insert(neighbor);
                                }
                            }
                        }
                        // Incoming neighbors, from the edge index
                        for &(_, source) in self.in_pairs(node_id) {
                            if !visited.contains(&source) {
                                next_level.insert(source);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }

            current_level = next_level;
        }

        // Add all visited nodes to selection (including the final level)
        self.selected_edges.clear();
        for node_id in visited {
            self.selected_nodes.insert(node_id);
        }
        for node_id in current_level {
            self.selected_nodes.insert(node_id);
        }

        Ok(())
    }

    /// Select top-K nodes by degree (used internally for centrality-based selection)
    #[pyo3(signature = (scores, k, include_ties=false))]
    #[inline]
    pub fn select_nodes_by_scores(
        &mut self,
        scores: FxHashMap<u64, f64>,
        k: usize,
        include_ties: bool,
    ) -> PyResult<()> {
        self.selected_edges.clear();
        if scores.is_empty() {
            return Ok(());
        }

        // Convert to vector and sort by score (descending)
        let mut scored_nodes = Vec::with_capacity(scores.len());
        scored_nodes.extend(scores);
        scored_nodes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if k == 0 {
            return Ok(());
        }

        // Select top k
        let actual_k = k.min(scored_nodes.len());

        if include_ties && actual_k > 0 {
            // Include all nodes with the same score as the k-th node
            let threshold_score = scored_nodes[actual_k - 1].1;
            for (node_id, score) in scored_nodes {
                if score >= threshold_score {
                    self.selected_nodes.insert(node_id);
                }
            }
        } else {
            // Just take the top k
            for (node_id, _score) in scored_nodes.iter().take(actual_k) {
                self.selected_nodes.insert(*node_id);
            }
        }

        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "Graph(nodes={}, edges={}, directed={})",
            self.num_nodes(),
            self.num_edges(),
            self.directed
        )
    }

    // ========== Random Graph Generators ==========

    /// Generate Erdős-Rényi G(n,p) random graph
    /// Each possible edge is included independently with probability p
    #[inline]
    #[pyo3(signature = (n, p, seed=None))]
    fn generate_gnp_graph(&mut self, n: usize, p: f64, seed: Option<Seed>) -> PyResult<()> {
        let seed = seed.map(u64::from);
        if !(0.0..=1.0).contains(&p) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Probability p must be between 0.0 and 1.0",
            ));
        }

        let mut rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };

        // Add nodes with integer IDs
        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(id);
        }

        for &node_id in &node_ids {
            self.add_node(Node::new(node_id, None, None))?;
        }

        // Join each pair with probability p, jumping from one joined pair to the next by a
        // geometric number of pairs (Batagelj and Brandes 2005), so the time is O(n + m) rather
        // than O(n^2). The pairs are taken in rows, by first node and then second, and in a
        // directed graph each row holds every other node.
        if n < 2 || p == 0.0 {
            return Ok(());
        }
        let directed = self.directed;
        let row_len = |i: usize| (if directed { n - 1 } else { n - 1 - i }) as u64;
        let total = if directed {
            n as u64 * (n as u64 - 1)
        } else {
            n as u64 * (n as u64 - 1) / 2
        };
        let log_q = (-p).ln_1p();
        self.edges.reserve((p * total as f64).min(1e9) as usize);
        let (mut i, mut start, mut end) = (0, 0u64, row_len(0));
        let mut k = 0u64;
        while k < total {
            let skip = ((-rng.gen::<f64>()).ln_1p() / log_q).floor();
            if skip >= (total - k) as f64 {
                break;
            }
            k += skip as u64;
            while k >= end {
                i += 1;
                start = end;
                end = start + row_len(i);
            }
            let c = (k - start) as usize;
            let j = match directed {
                true if c < i => c,
                true => c + 1,
                false => i + 1 + c,
            };
            self.insert_plain_edge(node_ids[i], node_ids[j]);
            k += 1;
        }

        Ok(())
    }

    /// Generate Erdős-Rényi G(n,m) random graph
    /// Graph with n nodes and exactly m randomly placed edges
    #[inline]
    #[pyo3(signature = (n, m, seed=None))]
    fn generate_gnm_graph(&mut self, n: usize, m: usize, seed: Option<Seed>) -> PyResult<()> {
        let seed = seed.map(u64::from);
        let mut rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };

        // Calculate maximum possible edges
        let ordered_pairs = n.checked_mul(n.saturating_sub(1)).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("{} nodes is too many", n))
        })?;
        let max_edges = if self.directed {
            ordered_pairs
        } else {
            ordered_pairs / 2
        };

        if m > max_edges {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot create {} edges with {} nodes (max: {})",
                m, n, max_edges
            )));
        }

        // Add nodes using next_node_id counter
        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(id);
        }

        for &node_id in &node_ids {
            self.add_node(Node::new(node_id, None, None))?;
        }

        // Above about a million possible edges, listing them all costs O(n²) memory (20,000
        // nodes would need 3 GB), so sample `m` of them instead. Smaller graphs keep the list
        // and shuffle, so the graph a given seed produces stays the same.
        if max_edges > 1 << 20 {
            for k in sample_indices(&mut rng, max_edges, m) {
                let (i, j) = if self.directed {
                    directed_pair(n, k)
                } else {
                    undirected_pair(n, k)
                };
                self.add_edge(Edge::new(0, node_ids[i], node_ids[j], None, None))?;
            }
            return Ok(());
        }

        // Generate all possible edges
        let mut possible_edges: Vec<(u64, u64)> = Vec::with_capacity(max_edges);

        if self.directed {
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        possible_edges.push((node_ids[i], node_ids[j]));
                    }
                }
            }
        } else {
            for i in 0..n {
                for j in (i + 1)..n {
                    possible_edges.push((node_ids[i], node_ids[j]));
                }
            }
        }

        // Randomly select m edges
        possible_edges.shuffle(&mut rng);
        for &(u, v) in possible_edges.iter().take(m) {
            self.add_edge(Edge::new(0, u, v, None, None))?;
        }

        Ok(())
    }

    /// Generate Barabási-Albert preferential attachment graph
    /// Grows a graph by adding nodes one at a time with preferential attachment
    #[inline]
    #[pyo3(signature = (n, m, seed=None))]
    fn generate_pa_graph(&mut self, n: usize, m: usize, seed: Option<Seed>) -> PyResult<()> {
        let seed = seed.map(u64::from);
        if m < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "m must be at least 1",
            ));
        }
        if m >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "m must be less than n",
            ));
        }

        let mut rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };

        // Generate node IDs using next_node_id counter
        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(id);
        }

        // Add first m+1 nodes in a clique
        for &id in &node_ids[..=m] {
            self.add_node(Node::new(id, None, None))?;
        }

        for i in 0..=m {
            for j in (i + 1)..=m {
                self.add_edge(Edge::new(0, node_ids[i], node_ids[j], None, None))?;
            }
        }

        // Each node appears in `ends` once per edge it has, so a uniform pick from the list
        // picks a node with probability proportional to its degree, in O(1)
        let mut ends: Vec<usize> = Vec::with_capacity(2 * m * n);
        for i in 0..=m {
            ends.extend(std::iter::repeat_n(i, m));
        }

        // Add remaining nodes with preferential attachment
        let mut chosen = vec![usize::MAX; n]; // the node a target was last picked for
        let mut targets: Vec<usize> = Vec::with_capacity(m);
        for (i, &new_id) in node_ids.iter().enumerate().skip(m + 1) {
            self.add_node(Node::new(new_id, None, None))?;

            // Select m distinct targets with probability proportional to degree
            targets.clear();
            while targets.len() < m {
                let target = ends[rng.gen_range(0..ends.len())];
                if chosen[target] != i {
                    chosen[target] = i;
                    targets.push(target);
                }
            }

            // Add edges to selected targets
            for &target in &targets {
                self.insert_plain_edge(new_id, node_ids[target]);
                ends.push(target);
                ends.push(i);
            }
        }

        Ok(())
    }

    /// Generate Watts-Strogatz small-world graph
    /// Creates a ring lattice with rewiring probability p
    #[inline]
    #[pyo3(signature = (n, k, p, seed=None))]
    fn generate_smallworld_graph(
        &mut self,
        n: usize,
        k: usize,
        p: f64,
        seed: Option<Seed>,
    ) -> PyResult<()> {
        let seed = seed.map(u64::from);
        if k >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "k must be less than n",
            ));
        }
        if k % 2 != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("k must be even"));
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Probability p must be between 0.0 and 1.0",
            ));
        }

        let mut rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };

        // Generate node IDs using next_node_id counter
        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(id);
        }

        // Add nodes
        for &node_id in &node_ids {
            self.add_node(Node::new(node_id, None, None))?;
        }

        // Ring lattice with k/2 neighbors on each side, then rewiring; shared with
        // `add_connected_watts_strogatz_graph()` so both draw the same graphs
        let edges = crate::algorithms::random_models::watts_strogatz(&mut rng, n, k, p);

        for (u_idx, v_idx) in edges {
            self.add_edge(Edge::new(0, node_ids[u_idx], node_ids[v_idx], None, None))?;
        }

        Ok(())
    }

    /// Generate Johnson graph J(n, k)
    ///
    /// Creates a graph where vertices are k-subsets of {0, 1, ..., n-1},
    /// and two vertices are adjacent if their subsets intersect in exactly k-1 elements
    /// (i.e., they differ by exactly one element).
    ///
    /// # Properties
    /// - Regular graph: each node has degree k(n-k)
    /// - Distance-regular
    /// C(n,k) vertices where C is binomial coefficient
    /// - Undirected, no self-loops
    ///
    /// # Arguments
    /// * `n` - Size of the base set (must be >= 0)
    /// * `k` - Size of each subset (must satisfy 0 <= k <= n)
    ///
    /// # Returns
    /// PyResult<()> - Ok if successful, Err if parameters invalid
    ///
    /// # Algorithm
    /// 1. Generate all k-combinations of {0, 1, ..., n-1}
    /// 2. For each pair of combinations, check if intersection size = k-1
    /// 3. Add edge if condition satisfied
    ///
    /// Time complexity: O(C(n,k)^2 * k) where C(n,k) is binomial coefficient
    #[pyo3(signature = (n, k))]
    #[inline]
    fn generate_johnson_graph(&mut self, n: usize, k: usize) -> PyResult<()> {
        if k > n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "k must be between 0 and n",
            ));
        }

        // Generate all k-combinations of {0, 1, ..., n-1}
        let elements: Vec<usize> = (0..n).collect();
        let combinations = Self::generate_combinations(&elements, k);

        // Labels are comma-separated sorted subsets; check them all before adding any node
        let labels: Vec<String> = combinations
            .iter()
            .map(|combo| {
                combo
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();
        self.check_new_labels(&labels)?;

        // Add nodes for each combination; node IDs are assigned sequentially
        let mut node_ids = Vec::with_capacity(combinations.len());
        for label in labels {
            let node_id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(node_id);
            self.add_node(Node::new(node_id, Some(label), None))?;
        }

        // Add edges between combinations that differ by exactly one element
        // Two k-subsets are adjacent if they intersect in k-1 elements
        for i in 0..combinations.len() {
            for j in (i + 1)..combinations.len() {
                let mut set_i = FxHashSet::with_capacity_and_hasher(k, Default::default());
                set_i.extend(combinations[i].iter().copied());
                let mut set_j = FxHashSet::with_capacity_and_hasher(k, Default::default());
                set_j.extend(combinations[j].iter().copied());

                // Intersection size
                let intersection_size = set_i.intersection(&set_j).count();

                if intersection_size == k.saturating_sub(1) {
                    let edge = Edge::new(0, node_ids[i], node_ids[j], None, None);
                    self.add_edge(edge)?;
                }
            }
        }

        Ok(())
    }

    /// Generate a random geometric graph.
    ///
    /// Places n nodes uniformly at random in the unit cube (or unit hypercube for
    /// higher dimensions), and connects nodes whose Euclidean distance is at most radius.
    ///
    /// # Arguments
    /// * `n` - Number of nodes to create
    /// * `radius` - Connection threshold distance
    /// * `dim` - Number of dimensions (default 2)
    /// * `p_norm` - Minkowski distance parameter (2.0 = Euclidean, default 2.0)
    /// * `seed` - Optional seed for reproducibility
    ///
    /// # Returns
    /// * `Ok(())` on success
    /// * `Err` if parameters are invalid
    #[pyo3(signature = (n, radius, dim=2, p_norm=2.0, seed=None))]
    fn generate_random_geometric_graph(
        &mut self,
        n: usize,
        radius: f64,
        dim: usize,
        p_norm: f64,
        seed: Option<Seed>,
    ) -> PyResult<()> {
        let seed = seed.map(u64::from);
        if radius < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "radius must be non-negative",
            ));
        }
        if dim < 1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "dimension must be at least 1",
            ));
        }
        if p_norm <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "p_norm must be positive",
            ));
        }

        if n == 0 {
            return Ok(());
        }

        // Create RNG with optional seed
        let mut rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };

        // Generate random positions in [0, 1]^dim for each node
        let positions: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..dim).map(|_| rng.gen::<f64>()).collect())
            .collect();

        // Store each position as JSON in its label; check them all before adding any node
        let labels: Vec<String> = positions
            .iter()
            .map(|pos| {
                format!(
                    "[{}]",
                    pos.iter()
                        .map(|x| format!("{:.6}", x))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        self.check_new_labels(&labels)?;

        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        for label in labels {
            let node_id = self.next_node_id;
            self.next_node_id += 1;
            node_ids.push(node_id);
            self.add_node(Node::new(node_id, Some(label), None))?;
        }

        // Pre-compute radius^p for comparison
        let radius_p = if p_norm == 2.0 {
            radius * radius // Compare squared distances for efficiency
        } else {
            radius.powf(p_norm)
        };

        // Connect nodes within radius using Minkowski distance
        for i in 0..n {
            for j in (i + 1)..n {
                let dist_p = if p_norm == 2.0 {
                    // Squared Euclidean distance (common case, optimized)
                    positions[i]
                        .iter()
                        .zip(positions[j].iter())
                        .map(|(a, b)| {
                            let diff = a - b;
                            diff * diff
                        })
                        .sum::<f64>()
                } else {
                    // General Minkowski distance
                    positions[i]
                        .iter()
                        .zip(positions[j].iter())
                        .map(|(a, b)| (a - b).abs().powf(p_norm))
                        .sum::<f64>()
                };

                if dist_p <= radius_p {
                    let edge = Edge::new(0, node_ids[i], node_ids[j], None, None);
                    self.add_edge(edge)?;
                }
            }
        }

        Ok(())
    }

    // ========== Community Detection ==========

    // ========== Structural Properties ==========

    /// Calculate graph density
    /// Density = actual edges / possible edges
    #[inline]
    fn density(&self) -> f64 {
        let n = self.num_nodes();
        if n <= 1 {
            return 0.0;
        }

        let actual_edges = self.num_edges() as f64;
        let possible_edges = if self.directed {
            (n * (n - 1)) as f64
        } else {
            (n * (n - 1)) as f64 * 0.5
        };

        if possible_edges == 0.0 {
            0.0
        } else {
            actual_edges * (1.0 / possible_edges)
        }
    }

    /// Check if graph is connected (for undirected) or weakly connected (for directed)
    #[inline]
    fn is_connected(&self) -> bool {
        let n = self.num_nodes();
        if n == 0 {
            return true;
        }

        let slots = NodeSlots::new(self);
        if self.directed {
            // Weak connectivity: join the ends of every edge, direction ignored
            let mut parent: Vec<usize> = (0..slots.len).collect();
            let find = |parent: &mut [usize], mut x: usize| {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            let mut parts = n;
            for edge in &self.edges {
                let a = find(&mut parent, slots.slot(edge.source));
                let b = find(&mut parent, slots.slot(edge.target));
                if a != b {
                    parent[a] = b;
                    parts -= 1;
                }
            }
            return parts == 1;
        }

        // DFS from any node
        let Some(&start_node) = self.nodes.keys().next() else {
            return true;
        };
        let mut visited = vec![false; slots.len];
        let mut reached = 1;
        let mut stack: Vec<u64> = Vec::with_capacity(n);
        stack.push(start_node);
        visited[slots.slot(start_node)] = true;
        while let Some(current) = stack.pop() {
            if let Some(neighbors) = self.adjacency_list.get(&current) {
                for &neighbor in neighbors {
                    let seen = &mut visited[slots.slot(neighbor)];
                    if !*seen {
                        *seen = true;
                        reached += 1;
                        stack.push(neighbor);
                    }
                }
            }
        }
        reached == n
    }

    /// Check if directed graph is a DAG (Directed Acyclic Graph)
    #[inline]
    fn is_dag(&self) -> PyResult<bool> {
        if !self.directed {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "is_dag() only works on directed graphs",
            ));
        }

        Ok(!crate::algorithms::cycles::has_directed_cycle(self))
    }

    /// Check if graph is simple (no self-loops or multi-edges)
    #[inline]
    fn is_simple(&self) -> bool {
        // Check for self-loops
        for edge in &self.edges {
            if edge.source == edge.target {
                return false;
            }
        }

        // Check for multi-edges
        let mut seen_edges: FxHashSet<(u64, u64)> =
            FxHashSet::with_capacity_and_hasher(self.num_edges(), Default::default());
        for edge in &self.edges {
            let edge_key = if self.directed {
                (edge.source, edge.target)
            } else {
                // Normalize undirected edge
                if edge.source <= edge.target {
                    (edge.source, edge.target)
                } else {
                    (edge.target, edge.source)
                }
            };

            if seen_edges.contains(&edge_key) {
                return false;
            }
            seen_edges.insert(edge_key);
        }

        true
    }

    /// Get degree distribution as a map from degree to count
    #[inline]
    fn degree_distribution(&self) -> FxHashMap<usize, usize> {
        let n = self.num_nodes();
        let mut distribution: FxHashMap<usize, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());

        // Total degree (in + out on directed graphs), matching get_degree()
        for (_, deg) in self.degrees_by_type("total") {
            *distribution.entry(deg).or_insert(0) += 1;
        }

        distribution
    }

    /// Check if graph is bipartite using BFS coloring
    #[inline]
    fn is_bipartite(&self) -> bool {
        // Same 2-coloring as bipartite_sets(), which ignores edge direction, so the two agree
        crate::algorithms::bipartite::bipartite_sets(self).is_ok()
    }

    /// Count self-loops in the graph
    #[inline]
    fn count_all_loops(&self) -> usize {
        self.edges.iter().filter(|e| e.source == e.target).count()
    }

    /// Count multi-edges (multiple edges between same node pair)
    /// Only counts parallel edges beyond the first one
    #[inline]
    fn count_multi_edges(&self) -> usize {
        let mut edge_pairs: FxHashMap<(u64, u64), usize> =
            FxHashMap::with_capacity_and_hasher(self.num_edges(), Default::default());

        for edge in &self.edges {
            // Undirected A-B and B-A are the same pair, as in is_simple()
            let key = if !self.directed && edge.source > edge.target {
                (edge.target, edge.source)
            } else {
                (edge.source, edge.target)
            };
            *edge_pairs.entry(key).or_insert(0) += 1;
        }

        // Count edges beyond the first for each pair
        edge_pairs
            .values()
            .filter(|&&count| count > 1)
            .map(|&count| count - 1)
            .sum()
    }

    /// Count mutual node pairs (bidirectional edges in directed graphs)
    /// Returns number of node pairs (a,b) where both (a->b) and (b->a) edges exist
    #[inline]
    fn count_mutual_node_pairs(&self) -> PyResult<usize> {
        if !self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Mutual node pairs only defined for directed graphs",
            ));
        }

        // Distinct (source, target) pairs, so parallel edges count once
        let mut edge_pairs: FxHashSet<(u64, u64)> =
            FxHashSet::with_capacity_and_hasher(self.num_edges(), Default::default());
        for edge in &self.edges {
            // Skip self-loops
            if edge.source != edge.target {
                edge_pairs.insert((edge.source, edge.target));
            }
        }

        // Count each mutual pair once, from its lower-ID end
        let mutual_count = edge_pairs
            .iter()
            .filter(|&&(src, tgt)| src < tgt && edge_pairs.contains(&(tgt, src)))
            .count();

        Ok(mutual_count)
    }

    /// Count asymmetric node pairs (one-way edges in directed graphs)
    /// Returns number of node pairs (a,b) where edge (a->b) exists but not (b->a)
    #[inline]
    fn count_asymmetric_node_pairs(&self) -> PyResult<usize> {
        if !self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Asymmetric node pairs only defined for directed graphs",
            ));
        }

        let mut edge_pairs: FxHashSet<(u64, u64)> =
            FxHashSet::with_capacity_and_hasher(self.num_edges(), Default::default());

        // Collect all edges
        for edge in &self.edges {
            // Skip self-loops
            if edge.source != edge.target {
                edge_pairs.insert((edge.source, edge.target));
            }
        }

        // Count edges without reverse
        let mut asymmetric_count = 0;
        for &(src, tgt) in &edge_pairs {
            if !edge_pairs.contains(&(tgt, src)) {
                asymmetric_count += 1;
            }
        }

        Ok(asymmetric_count)
    }

    /// Get average degree
    #[inline]
    fn average_degree(&self) -> f64 {
        let n = self.num_nodes();
        if n == 0 {
            return 0.0;
        }

        // For directed graphs `degree()` is the out-degree only; the documented
        // average is of total degree (in + out), and every arc adds one to each.
        let total_degree: usize = if self.directed {
            2 * self.edges.len()
        } else {
            self.nodes.keys().map(|&id| self.degree(id)).sum()
        };
        total_degree as f64 * (1.0 / n as f64)
    }

    /// Find articulation points (cut vertices) in an undirected graph
    /// Returns list of node IDs whose removal would disconnect the graph
    /// Uses Tarjan's algorithm with DFS
    fn get_articulation_points(&self) -> PyResult<Vec<u64>> {
        if self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Articulation points only defined for undirected graphs",
            ));
        }

        let n = self.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }

        let adj_list = &self.adjacency_list;
        let neighbors = |node: u64| adj_list.get(&node).map_or(&[][..], Vec::as_slice);
        // Discovery time, and the lowest discovery time reachable from each node's subtree
        let mut disc: FxHashMap<u64, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut low: FxHashMap<u64, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut ap = FxHashSet::with_capacity_and_hasher(n, Default::default()); // Articulation points
        let mut time = 0usize;

        // Run DFS from each unvisited node (handles disconnected components). The DFS keeps
        // its path on the heap (node, parent, neighbors not yet looked at), so a path of
        // millions of nodes can't overflow the stack.
        for &start_node in self.nodes.keys() {
            if disc.contains_key(&start_node) {
                continue;
            }
            time += 1;
            disc.insert(start_node, time);
            low.insert(start_node, time);
            let mut root_children = 0;
            let mut path: Vec<(u64, Option<u64>, &[u64])> =
                vec![(start_node, None, neighbors(start_node))];
            while let Some((node, parent, rest)) = path.last_mut() {
                let (node, parent) = (*node, *parent);
                match rest.split_first() {
                    Some((&neighbor, tail)) => {
                        *rest = tail;
                        if let Some(&d) = disc.get(&neighbor) {
                            if Some(neighbor) != parent {
                                // Update low value for back edge
                                let l = low.get_mut(&node).unwrap();
                                *l = (*l).min(d);
                            }
                        } else {
                            time += 1;
                            disc.insert(neighbor, time);
                            low.insert(neighbor, time);
                            path.push((neighbor, Some(node), neighbors(neighbor)));
                        }
                    }
                    None => {
                        path.pop();
                        let Some(parent) = parent else { continue };
                        // Check if subtree rooted at node has connection back to ancestors
                        let node_low = low[&node];
                        let l = low.get_mut(&parent).unwrap();
                        *l = (*l).min(node_low);
                        if path.len() == 1 {
                            root_children += 1;
                        } else if node_low >= disc[&parent] {
                            // If parent is not root and low[node] >= disc[parent], it's an AP
                            ap.insert(parent);
                        }
                    }
                }
            }
            // If the root has 2+ children, it's an AP
            if root_children > 1 {
                ap.insert(start_node);
            }
        }

        Ok(ap.into_iter().collect())
    }

    /// Compute eccentricity for each node (max distance to any other node)
    /// Returns HashMap of node -> eccentricity
    /// Eccentricity is infinity if graph is disconnected
    fn compute_eccentricities(&self) -> FxHashMap<u64, Option<usize>> {
        // Each node's eccentricity covers the nodes it reaches (its component, for unconnected
        // graphs); callers needing every node reached check connectivity themselves
        let csr = crate::algorithms::csr::Csr::successors(self);
        let reach = crate::algorithms::csr::reach_from_all(&csr);
        csr.ids
            .iter()
            .zip(reach)
            .map(|(&id, r)| (id, Some(r.eccentricity)))
            .collect()
    }

    /// Get periphery nodes (nodes with maximum eccentricity)
    /// Returns list of node IDs
    /// Returns empty list if graph is disconnected
    #[inline]
    fn get_periphery(&self) -> Vec<u64> {
        let eccentricities = self.compute_eccentricities();

        // Filter out None values (disconnected nodes)
        let valid_eccentricities: Vec<_> = eccentricities
            .iter()
            .filter_map(|(&node, ecc)| ecc.map(|e| (node, e)))
            .collect();

        if valid_eccentricities.is_empty() {
            return Vec::new();
        }

        let max_ecc = *valid_eccentricities.iter().map(|(_, e)| e).max().unwrap();

        let mut result = Vec::with_capacity(valid_eccentricities.len());
        for (node, e) in valid_eccentricities {
            if e == max_ecc {
                result.push(node);
            }
        }
        result
    }

    /// Get graph diameter (maximum eccentricity)
    /// Returns None if graph is disconnected
    #[inline]
    fn get_diameter(&self) -> Option<usize> {
        self.get_diameter_with_unconnected(true)
    }

    /// Get graph diameter with optional handling of disconnected graphs
    ///
    /// # Arguments
    /// * `unconnected` - If true (default), compute max diameter across all components.
    ///                   If false, return None for disconnected graphs.
    /// True when every node can reach every other: strongly connected if directed, connected
    /// otherwise. False for an empty graph.
    fn all_pairs_reachable(&self) -> bool {
        if self.directed {
            crate::algorithms::connectivity::count_strongly_connected_components(self) == Ok(1)
        } else {
            self.count_weakly_connected_components() == 1
        }
    }

    fn get_diameter_with_unconnected(&self, unconnected: bool) -> Option<usize> {
        // unconnected=false needs every node to reach every other: strong connectivity on
        // directed graphs (as get_mean_distance requires), plain connectivity otherwise
        let is_connected = self.all_pairs_reachable();

        // If unconnected=false and graph is disconnected, return None
        if !unconnected && !is_connected {
            return None;
        }

        // Compute eccentricities and return max
        let eccentricities = self.compute_eccentricities();
        eccentricities.values().filter_map(|&ecc| ecc).max()
    }

    /// Get graph radius (minimum eccentricity)
    /// Returns None if graph is disconnected (by default handles disconnected graphs)
    #[inline]
    fn get_radius(&self) -> Option<usize> {
        self.get_radius_with_unconnected(true)
    }

    /// Get graph radius with optional handling of disconnected graphs
    ///
    /// # Arguments
    /// * `unconnected` - If true (default), compute min radius across all components.
    ///                   If false, return None for disconnected graphs.
    fn get_radius_with_unconnected(&self, unconnected: bool) -> Option<usize> {
        // unconnected=false needs every node to reach every other: strong connectivity on
        // directed graphs (as get_mean_distance requires), plain connectivity otherwise
        let is_connected = self.all_pairs_reachable();

        // If unconnected=false and graph is disconnected, return None
        if !unconnected && !is_connected {
            return None;
        }

        self.center_eccentricities().into_values().min()
    }

    /// Eccentricities of the nodes eligible to be central (used by the radius and the center).
    ///
    /// A node's eccentricity only covers what it can reach, so a node reaching nothing (an
    /// isolated node, a sink) would have eccentricity 0 and pull the radius to 0. Only nodes that
    /// reach every node of their weakly connected component count, which on undirected graphs
    /// is every node. Single-node components are skipped unless every component is a single
    /// node (a graph without edges between distinct nodes), where each node is its own center
    /// with eccentricity 0. Empty when no node qualifies, e.g. a directed in-star.
    fn center_eccentricities(&self) -> FxHashMap<u64, usize> {
        let components = self.weakly_connected_components();
        if components.iter().all(|c| c.len() == 1) {
            return components.iter().map(|c| (c[0], 0)).collect();
        }
        let size: FxHashMap<u64, usize> = components
            .iter()
            .filter(|c| c.len() > 1)
            .flat_map(|c| c.iter().map(move |&node| (node, c.len())))
            .collect();
        let csr = crate::algorithms::csr::Csr::successors(self);
        let reach = crate::algorithms::csr::reach_from_all(&csr);
        csr.ids
            .iter()
            .zip(reach)
            .filter(|&(node, r)| size.get(node) == Some(&r.reached))
            .map(|(&node, r)| (node, r.eccentricity))
            .collect()
    }

    /// Get mean distance (average shortest path length)
    /// Returns None if graph is disconnected (by default handles disconnected graphs)
    /// Computes the average of all pairwise shortest path lengths
    #[inline]
    fn get_mean_distance(&self) -> Option<f64> {
        self.get_mean_distance_with_unconnected(true)
    }

    /// Get mean distance with optional handling of disconnected graphs
    ///
    /// # Arguments
    /// * `unconnected` - If true (default), compute weighted average across all components.
    ///                   If false, return None for disconnected graphs.
    fn get_mean_distance_with_unconnected(&self, unconnected: bool) -> Option<f64> {
        if self.num_nodes() == 0 {
            return None;
        }

        let csr = crate::algorithms::csr::Csr::successors(self);
        let reach = crate::algorithms::csr::reach_from_all(&csr);
        // unconnected=false needs every node to reach every other
        if !unconnected && reach.iter().any(|r| r.reached != csr.len()) {
            return None;
        }
        // Pairs at distance zero (each node to itself) are left out
        let total: u64 = reach.iter().map(|r| r.total).sum();
        let pairs: usize = reach.iter().map(|r| r.reached - 1).sum();
        if pairs == 0 {
            None
        } else {
            Some(total as f64 * (1.0 / pairs as f64))
        }
    }

    /// Get girth (length of shortest cycle)
    /// Returns None if graph is acyclic
    /// Uses BFS from each node to find shortest cycle, with early termination
    #[inline]
    fn get_girth(&self) -> Option<usize> {
        let n = self.num_nodes();
        if n == 0 {
            return None;
        }

        // Fast path 1: a self-loop is a cycle of length 1
        if self.edges.iter().any(|edge| edge.source == edge.target) {
            return Some(1);
        }

        // Fast path 2: in an undirected graph, parallel edges form a 2-cycle (a neighbor
        // listed twice)
        let slots = NodeSlots::new(self);
        if !self.directed {
            let mut listed_by = vec![u64::MAX; slots.len];
            for (&node, neighbors) in &self.adjacency_list {
                for &neighbor in neighbors {
                    let by = &mut listed_by[slots.slot(neighbor)];
                    if *by == node {
                        return Some(2);
                    }
                    *by = node;
                }
            }
        }

        let mut min_cycle: Option<usize> = None;
        let mut distance = vec![usize::MAX; slots.len];
        let mut parent = vec![u64::MAX; slots.len];
        // The BFS queue, which keeps every node reached so their distances can be reset
        let mut queue: Vec<u64> = Vec::with_capacity(n);

        // BFS from every node. Directed: a cycle through the start closes with an edge back
        // to it, of length dist(u) + 1. Undirected (simple by now): a non-tree edge u-w closes
        // a walk of length dist(u) + dist(w) + 1 containing a cycle, and from a node on a
        // shortest cycle this is exact.
        for &start_node in self.nodes.keys() {
            for &node in &queue {
                distance[slots.slot(node)] = usize::MAX;
            }
            queue.clear();
            distance[slots.slot(start_node)] = 0;
            parent[slots.slot(start_node)] = u64::MAX;
            queue.push(start_node);

            let mut head = 0;
            while let Some(&current) = queue.get(head) {
                head += 1;
                let current_slot = slots.slot(current);
                let current_dist = distance[current_slot];
                // Cycles found from here are at least 2 * dist (undirected) or dist + 1
                // (directed) long, so stop once they can't beat the best so far
                if let Some(current_min) = min_cycle {
                    let lower = if self.directed {
                        current_dist + 1
                    } else {
                        current_dist * 2
                    };
                    if lower >= current_min {
                        break;
                    }
                }
                let Some(neighbors) = self.adjacency_list.get(&current) else {
                    continue;
                };
                for &neighbor in neighbors {
                    let slot = slots.slot(neighbor);
                    let cycle_length = if self.directed {
                        (neighbor == start_node).then_some(current_dist + 1)
                    } else if parent[current_slot] == neighbor {
                        None
                    } else {
                        (distance[slot] != usize::MAX).then(|| current_dist + distance[slot] + 1)
                    };
                    if let Some(len) = cycle_length {
                        min_cycle = Some(min_cycle.map_or(len, |prev| prev.min(len)));
                        // Nothing shorter is left: 2-cycles (directed) or triangles
                        if len <= if self.directed { 2 } else { 3 } {
                            return min_cycle;
                        }
                    } else if distance[slot] == usize::MAX {
                        distance[slot] = current_dist + 1;
                        parent[slot] = current;
                        queue.push(neighbor);
                    }
                }
            }
        }

        min_cycle
    }

    /// Check if the graph is a tree
    ///
    /// A tree is a connected acyclic graph. For undirected graphs, this means:
    /// - Connected (single component)
    /// - No cycles
    /// - Has exactly n-1 edges where n is number of nodes
    ///
    /// For directed graphs, use is_arborescence() instead.
    ///
    /// # Returns
    /// true if graph is a tree, false otherwise
    #[inline]
    fn is_tree(&self) -> bool {
        let n = self.num_nodes();

        // Directed graphs should use is_arborescence(), whatever their size
        if self.directed {
            return false;
        }

        // Empty graph or single node is considered a tree, unless the node has a self-loop
        if n == 0 || n == 1 {
            return self.num_edges() == 0;
        }

        // A tree with n nodes has exactly n-1 edges
        if self.num_edges() != n - 1 {
            return false;
        }

        // Must be connected
        if self.count_weakly_connected_components() != 1 {
            return false;
        }

        // Must be acyclic (if connected and has n-1 edges, it's automatically acyclic)
        // But we can verify by checking for cycles
        true
    }

    /// Check if the graph is a forest
    ///
    /// A forest is a disjoint union of trees (acyclic graph).
    /// For a graph with n nodes, k components, and e edges:
    /// - Forest condition: e = n - k
    ///
    /// For directed graphs, checks if it's a collection of arborescences.
    ///
    /// # Returns
    /// true if graph is a forest, false otherwise
    #[inline]
    fn is_forest(&self) -> bool {
        let n = self.num_nodes();

        // Empty graph is a forest
        if n == 0 {
            return true;
        }

        // For directed graphs, not implemented (would need to check each component is arborescence)
        if self.directed {
            return false;
        }

        let k = self.count_weakly_connected_components();
        let e = self.num_edges();

        // Forest condition: e = n - k
        // Each tree with n_i nodes has n_i - 1 edges
        // Sum over all trees: sum(n_i - 1) = sum(n_i) - k = n - k
        e == n - k
    }

    /// Check if the directed graph is an arborescence
    ///
    /// An arborescence (directed tree) is a directed graph where:
    /// - Has exactly one node with in-degree 0 (the root)
    /// - All other nodes have in-degree 1
    /// - The graph is connected (when viewed as undirected)
    /// - Has exactly n-1 edges
    ///
    /// For undirected graphs, use is_tree() instead.
    ///
    /// # Returns
    /// true if graph is an arborescence, false otherwise
    #[inline]
    fn is_arborescence(&self) -> bool {
        let n = self.num_nodes();

        // Empty graph or single node is an arborescence
        if n == 0 || n == 1 {
            return true;
        }

        // Only for directed graphs
        if !self.directed {
            return false;
        }

        // Must have exactly n-1 edges
        if self.num_edges() != n - 1 {
            return false;
        }

        // Check in-degrees
        let mut root_count = 0;
        for &node_id in self.nodes.keys() {
            let in_degree = self.in_degree(node_id);

            if in_degree == 0 {
                root_count += 1;
                if root_count > 1 {
                    return false; // Multiple roots
                }
            } else if in_degree != 1 {
                return false; // Node has in-degree > 1
            }
        }

        // Must have exactly one root
        if root_count != 1 {
            return false;
        }

        // Must be weakly connected
        if self.count_weakly_connected_components() != 1 {
            return false;
        }

        true
    }

    /// Check if the graph is planar: whether it can be drawn in the plane without edge
    /// crossings. Exact (the left-right planarity test in `algorithms::planarity`); edge
    /// direction, self-loops and parallel edges are ignored.
    fn is_planar(&self) -> bool {
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let index: FxHashMap<u64, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let edges: Vec<(usize, usize)> = self
            .edges()
            .into_iter()
            .map(|(_, s, t)| (index[&s], index[&t]))
            .collect();
        crate::algorithms::planarity::is_planar_edges(ids.len(), &edges)
    }

    /// Check if this graph is isomorphic to another graph.
    /// Two graphs are isomorphic if there exists a bijection between their
    /// nodes that preserves adjacency.
    ///
    /// This implementation uses a simple necessary conditions check:
    /// - Same number of nodes
    /// - Same number of edges
    /// - Same degree sequence
    /// - Same directedness
    ///
    /// Note: These are necessary but not sufficient conditions. This is a
    /// heuristic check that will correctly identify *non-isomorphic* graphs
    /// but may give false positives. A complete isomorphism test requires
    /// algorithms like VF2.
    ///
    /// # Arguments
    /// * `other` - Another graph to compare with
    ///
    /// # Returns
    /// true if graphs satisfy isomorphism conditions, false otherwise
    fn is_isomorphic(&self, other: &Graph) -> bool {
        // Must have same directedness
        if self.directed != other.directed {
            return false;
        }

        // Must have same number of nodes
        if self.num_nodes() != other.num_nodes() {
            return false;
        }

        // Must have same number of edges
        if self.num_edges() != other.num_edges() {
            return false;
        }

        // Must have same degree sequence
        let mut degrees1: Vec<usize> = self
            .nodes
            .keys()
            .map(|&node_id| self.degree(node_id))
            .collect();
        degrees1.sort_unstable();

        let mut degrees2: Vec<usize> = other
            .nodes
            .keys()
            .map(|&node_id| other.degree(node_id))
            .collect();
        degrees2.sort_unstable();

        if degrees1 != degrees2 {
            return false;
        }

        // Passed necessary conditions
        true
    }

    /// Find all maximal cliques in the graph using the Bron-Kerbosch algorithm.
    /// A clique is a subset of nodes where every pair is connected.
    /// A maximal clique cannot be extended by adding another node.
    ///
    /// Only works on undirected graphs.
    ///
    /// # Returns
    /// Vector of cliques, where each clique is a vector of node IDs
    fn find_cliques(&self) -> PyResult<Vec<Vec<u64>>> {
        if self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "find_cliques() only works on undirected graphs",
            ));
        }

        let mut cliques = Vec::new();
        let mut r = FxHashSet::default(); // Current clique being built
        let mut p: FxHashSet<u64> = self.nodes.keys().copied().collect(); // Candidate nodes
        let mut x = FxHashSet::default(); // Already processed nodes

        self.bron_kerbosch_internal(&mut r, &mut p, &mut x, &mut cliques);

        Ok(cliques)
    }

    /// Find a maximum clique (largest clique) in the graph.
    /// Returns one of potentially multiple maximum cliques.
    ///
    /// Only works on undirected graphs.
    ///
    /// # Returns
    /// Vector of node IDs forming a maximum clique, or empty vector if graph is empty
    fn max_clique(&self) -> PyResult<Vec<u64>> {
        let cliques = self.find_cliques()?;

        Ok(cliques
            .into_iter()
            .max_by_key(|clique| clique.len())
            .unwrap_or_default())
    }

    /// Get the clique number (size of the maximum clique).
    ///
    /// Only works on undirected graphs.
    ///
    /// # Returns
    /// Size of the maximum clique (0 if graph is empty)
    fn clique_number(&self) -> PyResult<usize> {
        let max_clique = self.max_clique()?;
        Ok(max_clique.len())
    }

    /// Breadth-first search (BFS) traversal from a start node
    /// Returns list of node IDs in BFS order
    ///
    /// # Arguments
    /// * `start` - Starting node ID
    ///
    /// # Returns
    /// Vector of node IDs visited in BFS order
    #[inline]
    fn bfs(&self, start: u64) -> PyResult<Vec<u64>> {
        if !self.nodes.contains_key(&start) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Node {} not found in graph",
                start
            )));
        }

        let mut visited = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        let mut result = Vec::new();

        visited.insert(start);
        queue.push_back(start);
        result.push(start);

        while let Some(current) = queue.pop_front() {
            if let Some(neighbors) = self.adjacency_list.get(&current) {
                for &neighbor in neighbors {
                    if visited.insert(neighbor) {
                        queue.push_back(neighbor);
                        result.push(neighbor);
                    }
                }
            }
        }

        Ok(result)
    }

    /// Depth-first search (DFS) traversal from a start node
    /// Returns list of node IDs in DFS order
    ///
    /// # Arguments
    /// * `start` - Starting node ID
    ///
    /// # Returns
    /// Vector of node IDs visited in DFS order
    #[inline]
    fn dfs(&self, start: u64) -> PyResult<Vec<u64>> {
        if !self.nodes.contains_key(&start) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Node {} not found in graph",
                start
            )));
        }

        let mut visited = FxHashSet::default();
        let mut stack = vec![start];
        let mut result = Vec::new();

        while let Some(current) = stack.pop() {
            if visited.insert(current) {
                result.push(current);

                if let Some(neighbors) = self.adjacency_list.get(&current) {
                    // Push neighbors in reverse order to maintain left-to-right traversal
                    for &neighbor in neighbors.iter().rev() {
                        if !visited.contains(&neighbor) {
                            stack.push(neighbor);
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    /// Get adhesion: the edge connectivity of an undirected graph (the minimum
    /// number of edges whose removal disconnects it).
    #[inline]
    fn get_adhesion(&self) -> PyResult<usize> {
        if self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Adhesion currently only implemented for undirected graphs",
            ));
        }
        self.edge_connectivity()
    }

    /// Get cohesion: the node connectivity of an undirected graph (the minimum
    /// number of nodes whose removal disconnects it).
    #[inline]
    fn get_cohesion(&self) -> PyResult<usize> {
        if self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Cohesion currently only implemented for undirected graphs",
            ));
        }
        self.node_connectivity()
    }

    /// Compute node connectivity between two nodes
    ///
    /// Node connectivity is the minimum number of nodes that must be removed
    /// to disconnect source from target. Uses Menger's theorem: this equals
    /// the maximum number of node-disjoint paths between the nodes.
    ///
    /// Implementation: Transform graph by splitting each node v into v_in and v_out
    /// with edge (v_in, v_out) of capacity 1. This converts node connectivity to
    /// edge connectivity, which we compute using max-flow.
    pub fn node_connectivity_between(&self, source: u64, target: u64) -> PyResult<usize> {
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} does not exist",
                source
            )));
        }
        if !self.nodes.contains_key(&target) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} does not exist",
                target
            )));
        }
        if source == target {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Source and target must be different nodes",
            ));
        }

        // Special case: nodes in different components have connectivity 0. The
        // component map follows out-edges only, so on a digraph leave this to the
        // max-flow below, which finds 0 by itself when target can't be reached.
        if !self.directed && !self.is_connected() {
            // Check if source and target are in same component
            let components = self.find_connected_components();
            let source_comp = components.get(&source);
            let target_comp = components.get(&target);

            if source_comp != target_comp {
                return Ok(0);
            }
        }

        // Build transformed graph for node connectivity.
        // Every node v becomes v_in (v*2) and v_out (v*2+1). Internal nodes get a
        // capacity-1 edge v_in -> v_out (removing v costs 1); source and target get
        // none, and the flow runs from source_out to target_in. Splitting *every*
        // node keeps all transformed ids in one space: leaving source/target as raw
        // ids let them collide with another node's split id (e.g. node 6 vs. 3*2).
        let n = self.num_nodes();
        let estimated_capacity = n + self.edges.len() * 2;
        let mut capacity: FxHashMap<(u64, u64), usize> =
            FxHashMap::with_capacity_and_hasher(estimated_capacity, Default::default());

        for &node in self.nodes.keys() {
            if node != source && node != target {
                capacity.insert((node * 2, node * 2 + 1), 1);
            }
        }

        // Add edges from original graph: u_out -> v_in (and v_out -> u_in if undirected).
        // Capacity stays 1 under parallel edges, so a doubled source-target edge is still
        // one path rather than two.
        for edge in &self.edges {
            let (s, t) = (edge.source, edge.target);
            capacity.insert((s * 2 + 1, t * 2), 1);
            if !self.directed {
                capacity.insert((t * 2 + 1, s * 2), 1);
            }
        }
        let (flow_source, flow_sink) = (source * 2 + 1, target * 2);

        // Run max-flow from source to target on transformed graph
        let mut residual = capacity;
        let (max_flow, _) = Self::saturate(flow_source, flow_sink, &mut residual);

        Ok(max_flow)
    }

    /// Compute global node connectivity
    ///
    /// Returns the minimum number of nodes whose removal disconnects the graph
    /// (for a digraph, leaves it not strongly connected), or n - 1 if every
    /// ordered pair of distinct nodes is joined by an arc. This is the minimum
    /// local node connectivity over the pairs (u, v) with no edge u -> v; on a
    /// digraph those pairs are ordered (Even and Tarjan 1975), since cutting u
    /// off from v is not the same as cutting v off from u.
    pub fn node_connectivity(&self) -> PyResult<usize> {
        let n = self.num_nodes();

        if n <= 1 {
            return Ok(0);
        }

        // A digraph that is only weakly connected already has a node that can't
        // reach another, so nothing needs removing.
        let connected = if self.directed {
            self.is_strongly_connected()?
        } else {
            self.is_connected()
        };
        if !connected {
            return Ok(0);
        }

        // Distinct out-neighbors (all neighbors if undirected) and in-neighbors,
        // ignoring self-loops and parallel edges, which don't affect node cuts.
        let mut nodes: Vec<u64> = self.nodes.keys().copied().collect();
        nodes.sort(); // Ensure consistent ordering
        let mut succ: FxHashMap<u64, FxHashSet<u64>> =
            nodes.iter().map(|&v| (v, FxHashSet::default())).collect();
        let mut pred = succ.clone();
        for e in &self.edges {
            if e.source == e.target {
                continue;
            }
            succ.get_mut(&e.source).unwrap().insert(e.target);
            pred.get_mut(&e.target).unwrap().insert(e.source);
            if !self.directed {
                succ.get_mut(&e.target).unwrap().insert(e.source);
                pred.get_mut(&e.source).unwrap().insert(e.target);
            }
        }

        // Removing all of a node's out- (or in-) neighbors cuts it off, so the
        // connectivity is at most the smallest such count, and n - 1 when every
        // pair is joined.
        let mut min_connectivity = nodes
            .iter()
            .map(|v| succ[v].len().min(pred[v].len()))
            .min()
            .unwrap_or(0);
        if min_connectivity <= 1 {
            return Ok(min_connectivity);
        }

        // One split network serves every pair, and its flows stop at the smallest
        // connectivity found so far, since only a smaller one matters.
        let index: FxHashMap<u64, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let arcs: Vec<(usize, usize)> = nodes
            .iter()
            .enumerate()
            .flat_map(|(i, v)| succ[v].iter().map(move |w| (i, w)))
            .map(|(i, w)| (i, index[w]))
            .collect();
        let mut network =
            crate::algorithms::connectivity_extras::SplitNetwork::new(nodes.len(), &arcs);
        if !self.directed {
            let mut adj = vec![Vec::new(); nodes.len()];
            for &(a, b) in &arcs {
                adj[a].push(b);
            }
            for list in &mut adj {
                list.sort_unstable();
            }
            let k = crate::algorithms::connectivity_extras::undirected_node_connectivity(
                &adj,
                &mut network,
            );
            return Ok(k as usize);
        }

        // On a digraph, only the first k + 1 nodes need to be sources (Even 1975): a minimum
        // cut of size k misses one of them, which it separates from some other node, in one
        // direction or the other, so both orders are checked.
        for (i, &u) in nodes.iter().enumerate() {
            if i > min_connectivity {
                break;
            }
            for (j, &v) in nodes.iter().enumerate() {
                if i == j {
                    continue;
                }
                for ((a, ai), (b, bi)) in [((u, i), (v, j)), ((v, j), (u, i))] {
                    if succ[&a].contains(&b) {
                        continue;
                    }
                    let conn = network.connectivity(ai, bi, min_connectivity as i64) as usize;
                    min_connectivity = min_connectivity.min(conn);

                    // A connected graph can't do better than 1
                    if min_connectivity == 1 {
                        return Ok(1);
                    }
                }
            }
        }

        Ok(min_connectivity)
    }

    /// Find cohesive blocks in the graph
    ///
    /// A k-cohesive block is a maximal subgraph where at least k nodes must be removed
    /// to disconnect it. Returns hierarchical structure where child blocks have higher
    /// cohesion than their parents.
    ///
    /// Based on Moody & White (2003) "Structural Cohesion and Embeddedness"
    ///
    /// Returns:
    ///   - blocks: Vec of node sets (each block as list of labels)
    ///   - cohesion: Vec of k-values (cohesion of each block)
    ///   - parent: Vec of parent block indices (None for root blocks)
    pub fn cohesive_blocks(&self, py: Python) -> PyResult<PyObject> {
        let n = self.num_nodes();

        // Handle empty or trivial graphs
        if n == 0 {
            return Ok((
                vec![] as Vec<Vec<u64>>,
                vec![] as Vec<usize>,
                vec![] as Vec<Option<usize>>,
            )
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }

        if n == 1 {
            let node_id = *self.nodes.keys().next().unwrap();
            return Ok((vec![vec![node_id]], vec![0_usize], vec![None::<usize>])
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }

        // If graph is disconnected, process each component separately
        if !self.is_connected() {
            let component_map = self.find_connected_components();
            let mut all_blocks = Vec::new();
            let mut all_cohesions = Vec::new();
            let mut all_parents = Vec::new();

            // Group nodes by component ID
            let mut comp_groups: FxHashMap<usize, Vec<u64>> =
                FxHashMap::with_capacity_and_hasher(component_map.len(), Default::default());
            for (&node, &comp_id) in &component_map {
                comp_groups.entry(comp_id).or_default().push(node);
            }

            for comp_nodes in comp_groups.values() {
                if comp_nodes.len() > 1 {
                    // Process each component recursively
                    // Use a separate blocks vector for each component
                    let (comp_blocks, comp_cohesions, comp_parents) =
                        self.cohesive_blocks_for_subgraph(comp_nodes)?;

                    // Parent indices are local to the component; shift them
                    let offset = all_blocks.len();
                    all_blocks.extend(comp_blocks);
                    all_cohesions.extend(comp_cohesions);
                    all_parents.extend(comp_parents.into_iter().map(|p| p.map(|i| i + offset)));
                } else if comp_nodes.len() == 1 {
                    // Single node component
                    all_blocks.push(comp_nodes.clone());
                    all_cohesions.push(0);
                    all_parents.push(None);
                }
            }

            // Return node IDs directly (no label conversion)
            return Ok((all_blocks, all_cohesions, all_parents)
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }

        // Process connected graph
        let all_nodes: Vec<u64> = self.nodes.keys().copied().collect();
        let (blocks, cohesions, parents) = self.cohesive_blocks_for_subgraph(&all_nodes)?;

        // Return node IDs directly (no label conversion)
        Ok((blocks, cohesions, parents)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    /// Get eccentricity for each node
    /// Eccentricity is the maximum distance from a node to any other node
    /// Returns HashMap mapping node ID to eccentricity (None if disconnected)
    #[inline]
    fn get_eccentricity(&self) -> FxHashMap<u64, Option<usize>> {
        self.compute_eccentricities()
    }

    /// Get radiality centrality for each node
    /// Radiality = (diameter + 1 - eccentricity) / (n - 1)
    /// Measures how central a node is based on eccentricity
    /// Returns HashMap mapping node ID to radiality (None if graph disconnected)
    #[inline]
    fn get_radiality(&self) -> FxHashMap<u64, Option<f64>> {
        let n = self.num_nodes();
        if n <= 1 {
            return self.nodes.keys().map(|&id| (id, Some(0.0))).collect();
        }

        // Eccentricities are measured within each component, so radiality (which compares
        // them against one graph-wide diameter) is only meaningful for connected graphs
        if self.count_weakly_connected_components() != 1 {
            return self.nodes.keys().map(|&id| (id, None)).collect();
        }

        let eccentricities = self.compute_eccentricities();
        let diameter = self.get_diameter();

        match diameter {
            Some(d) => {
                let inv_denom = 1.0 / (n - 1) as f64;
                eccentricities
                    .into_iter()
                    .map(|(node, ecc)| {
                        let radiality = ecc.map(|e| (d + 1 - e) as f64 * inv_denom);
                        (node, radiality)
                    })
                    .collect()
            }
            None => {
                // Graph is disconnected
                eccentricities
                    .into_keys()
                    .map(|node| (node, None))
                    .collect()
            }
        }
    }

    /// Get closeness vitality for each node
    /// Measures importance by the change in total distance when node is removed
    /// vitality(v) = sum_distances(G) - sum_distances(G - v)
    /// Higher values indicate more important nodes
    ///
    /// One breadth-first search per source, on several threads, with only the distances that
    /// removing each node changes re-solved (see `node_vitality::hop_vitalities`)
    #[inline]
    fn get_closeness_vitality(&self) -> FxHashMap<u64, f64> {
        crate::algorithms::node_vitality::hop_closeness_vitality(self)
    }

    /// Get reciprocity (fraction of reciprocal edges in a directed graph)
    /// Reciprocity is the fraction of edges that have a reverse edge
    /// Only defined for directed graphs
    /// Returns a value between 0.0 (no reciprocal edges) and 1.0 (all edges reciprocal)
    #[inline]
    fn get_reciprocity(&self) -> PyResult<f64> {
        if !self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Reciprocity only defined for directed graphs",
            ));
        }

        if self.edges.is_empty() {
            return Ok(0.0);
        }

        // Count reciprocal edges
        let mut reciprocal_count = 0;

        // Build a set of edges for fast lookup
        let m = self.num_edges();
        let mut edge_set = FxHashSet::with_capacity_and_hasher(m, Default::default());
        edge_set.extend(self.edges.iter().map(|e| (e.source, e.target)));

        // Check each edge for a reverse edge
        for edge in &self.edges {
            // Skip self-loops
            if edge.source == edge.target {
                continue;
            }

            // Check if reverse edge exists
            if edge_set.contains(&(edge.target, edge.source)) {
                reciprocal_count += 1;
            }
        }

        // Each reciprocal pair is counted twice (once from each direction)
        // So we divide by 2 to get the number of reciprocal pairs
        // Then divide by total edges to get the fraction
        let inv_edges = 1.0 / self.edges.len() as f64;
        let reciprocity = (reciprocal_count as f64) * inv_edges;

        Ok(reciprocity)
    }

    /// Count triangles in the graph
    /// Returns a Python dictionary mapping node labels to triangle counts
    ///
    /// For undirected graphs, counts the number of triangles that include each node.
    /// For directed graphs, counts directed triangles (closed triplets).
    ///
    /// # Time Complexity
    /// O(m * d_max) where m is the number of edges and d_max is the maximum degree
    ///
    /// # Returns
    /// Dictionary mapping node labels (or IDs as strings) to triangle counts
    ///
    /// # Example
    /// ```python
    /// import edgecase as ec
    /// g = ec.Graph()
    /// g.add_edges([("A", "B"), ("B", "C"), ("C", "A")])
    /// counts = g.count_triangles()
    /// # Returns: {node_id_a: 1, node_id_b: 1, node_id_c: 1}
    /// ```
    pub fn count_triangles(&self, py: Python) -> PyResult<Py<PyDict>> {
        let triangle_counts = crate::algorithms::structural::count_triangles(self);

        // Convert to Python dict with node IDs
        let result = PyDict::new(py);
        for (node_id, count) in triangle_counts {
            result.set_item(node_id, count)?;
        }

        Ok(result.into())
    }

    /// List all triangles in the graph
    /// Returns a list of triangles, where each triangle is a tuple of three node labels
    ///
    /// For undirected graphs, returns unique triangles.
    /// For directed graphs, returns directed triangles (closed triplets).
    ///
    /// # Time Complexity
    /// O(m * d_max) where m is the number of edges and d_max is the maximum degree
    ///
    /// # Returns
    /// List of tuples (node_id1, node_id2, node_id3) representing triangles
    ///
    /// # Example
    /// ```python
    /// import edgecase as ec
    /// g = ec.Graph()
    /// g.add_edges([("A", "B"), ("B", "C"), ("C", "A")])
    /// triangles = g.list_triangles()
    /// # Returns: [(a_id, b_id, c_id)] where a_id, b_id, c_id are node IDs
    /// ```
    pub fn list_triangles(&self, py: Python) -> PyResult<Py<PyList>> {
        let triangles = crate::algorithms::structural::list_triangles(self);

        // Convert to Python list with node IDs
        let result = PyList::empty(py);
        for (n1, n2, n3) in triangles {
            let tuple = PyTuple::new(py, [n1, n2, n3])?;
            result.append(tuple)?;
        }

        Ok(result.into())
    }

    /// Compute global transitivity (clustering coefficient)
    /// Transitivity = 3 * (number of triangles) / (number of connected triples)
    ///
    /// For undirected graphs, a connected triple is a set of three nodes where
    /// at least two edges connect them (a path of length 2).
    ///
    /// Returns None if there are no connected triples in the graph.
    ///
    /// # Time Complexity
    /// O(m * d_max) where m is the number of edges and d_max is the maximum degree
    ///
    /// # Returns
    /// Global clustering coefficient as a float, or None if undefined
    ///
    /// # Example
    /// ```python
    /// import edgecase as ec
    /// g = ec.Graph()
    /// g.add_edges([("A", "B"), ("B", "C"), ("C", "A")])
    /// trans = g.transitivity()
    /// # Returns: 1.0 (perfect triangle)
    /// ```
    pub fn transitivity(&self) -> Option<f64> {
        crate::algorithms::structural::transitivity(self)
    }

    /// Compute local clustering coefficient for each node
    /// For undirected graphs: C(v) = 2 * triangles(v) / (degree(v) * (degree(v) - 1))
    /// For directed graphs: Fagiolo's directed clustering, as in `networkx.clustering`
    ///
    /// Returns None for nodes with degree < 2 (no triangles possible)
    ///
    /// # Time Complexity
    /// O(m * d_max) where m is the number of edges and d_max is the maximum degree
    ///
    /// # Returns
    /// Dictionary mapping node labels to clustering coefficients (or None)
    ///
    /// # Example
    /// ```python
    /// import edgecase as ec
    /// g = ec.Graph()
    /// g.add_edges([("A", "B"), ("B", "C"), ("C", "A"), ("A", "D")])
    /// clustering = g.local_clustering_coefficient()
    /// # Returns clustering coefficient for each node (by node ID)
    /// ```
    pub fn local_clustering_coefficient(&self, py: Python) -> PyResult<Py<PyDict>> {
        let clustering = crate::algorithms::structural::local_clustering_coefficient(self);

        // Convert to Python dict with node IDs
        let result = PyDict::new(py);
        for (node_id, coeff_opt) in clustering {
            match coeff_opt {
                Some(coeff) => result.set_item(node_id, coeff)?,
                None => result.set_item(node_id, py.None())?,
            }
        }

        Ok(result.into())
    }

    /// Get minimum cut between two nodes using Ford-Fulkerson with BFS (Edmonds-Karp)
    /// Returns the size of the minimum cut that separates source from sink
    /// This is equivalent to the maximum flow from source to sink
    fn get_min_cut_between(&self, source: u64, sink: u64) -> PyResult<usize> {
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} does not exist",
                source
            )));
        }
        if !self.nodes.contains_key(&sink) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} does not exist",
                sink
            )));
        }
        if source == sink {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Source and target must be different nodes",
            ));
        }

        // Build capacity matrix (using adjacency list representation for efficiency)
        // For unweighted graphs, each edge has capacity 1
        let estimated_size = if self.directed {
            self.edges.len()
        } else {
            self.edges.len() * 2
        };
        let mut capacity: FxHashMap<(u64, u64), usize> =
            FxHashMap::with_capacity_and_hasher(estimated_size, Default::default());

        for edge in &self.edges {
            let key = (edge.source, edge.target);
            *capacity.entry(key).or_insert(0) += 1;

            // For undirected graphs, add reverse edge
            if !self.directed {
                let rev_key = (edge.target, edge.source);
                *capacity.entry(rev_key).or_insert(0) += 1;
            }
        }

        // Ford-Fulkerson with BFS (Edmonds-Karp algorithm)
        let mut residual = capacity;
        let (max_flow, _) = Self::saturate(source, sink, &mut residual);

        Ok(max_flow)
    }

    /// Get minimum edge cut between two nodes
    /// Returns the set of edges (as tuples) that form the minimum cut separating source from sink
    /// Uses Ford-Fulkerson algorithm and then identifies the cut edges
    pub fn minimum_edge_cut<'py>(
        &self,
        py: Python<'py>,
        source: u64,
        sink: u64,
    ) -> PyResult<Bound<'py, PySet>> {
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} does not exist",
                source
            )));
        }
        if !self.nodes.contains_key(&sink) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} does not exist",
                sink
            )));
        }
        if source == sink {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Source and target must be different nodes",
            ));
        }

        // Build capacity matrix
        let estimated_size = if self.directed {
            self.edges.len()
        } else {
            self.edges.len() * 2
        };
        let mut capacity: FxHashMap<(u64, u64), usize> =
            FxHashMap::with_capacity_and_hasher(estimated_size, Default::default());

        for edge in &self.edges {
            let key = (edge.source, edge.target);
            *capacity.entry(key).or_insert(0) += 1;

            if !self.directed {
                let rev_key = (edge.target, edge.source);
                *capacity.entry(rev_key).or_insert(0) += 1;
            }
        }

        // Run max flow algorithm
        let mut residual = capacity;
        let (_, nbrs) = Self::saturate(source, sink, &mut residual);

        // Find reachable nodes from source in residual graph
        let reachable = Self::residual_reachable(source, &residual, &nbrs);

        // Find cut edges: edges from reachable to non-reachable nodes
        let result = PySet::empty(py)?;
        for edge in &self.edges {
            let in_source_side = reachable.contains(&edge.source);
            let in_sink_side = reachable.contains(&edge.target);

            // For undirected graphs, we need to check both directions
            if !self.directed {
                if (in_source_side && !in_sink_side) || (!in_source_side && in_sink_side) {
                    let edge_tuple = (edge.source, edge.target);
                    result.add(edge_tuple)?;
                }
            } else {
                // For directed graphs, only edges going from source side to sink side
                if in_source_side && !in_sink_side {
                    let edge_tuple = (edge.source, edge.target);
                    result.add(edge_tuple)?;
                }
            }
        }

        Ok(result)
    }

    /// Get minimum node cut between two nodes
    /// Returns the set of nodes whose removal disconnects source from sink
    /// Uses transformation to edge connectivity problem
    pub fn minimum_node_cut<'py>(
        &self,
        py: Python<'py>,
        source: u64,
        sink: u64,
    ) -> PyResult<Bound<'py, PySet>> {
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} does not exist",
                source
            )));
        }
        if !self.nodes.contains_key(&sink) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} does not exist",
                sink
            )));
        }
        if source == sink {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Source and target must be different nodes",
            ));
        }
        // A direct source -> sink edge (either orientation when undirected) can't be cut by
        // removing other nodes. It would also carry unbounded flow and corrupt the residual
        if !self.find_edge_ids(source, sink).is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source {} and sink {} are adjacent, so no node cut separates them",
                source, sink
            )));
        }

        // Node connectivity is computed by transforming to edge connectivity:
        // Split each node v into v_in and v_out with an edge of capacity 1
        // This ensures removing a node requires removing its internal edge

        // Create node mapping: original_node -> (in_node, out_node)
        // Use high IDs to avoid collisions: in = id * 2, out = id * 2 + 1
        let max_id = self.nodes.keys().max().copied().unwrap_or(0);
        let offset = max_id + 1;

        // Build capacity matrix for transformed graph
        let mut capacity: FxHashMap<(u64, u64), usize> = FxHashMap::default();

        // Add internal edges (node capacity = 1)
        // Exception: source and sink have infinite capacity (don't count them in the cut)
        for &node_id in self.nodes.keys() {
            let in_node = node_id + offset;
            let out_node = node_id + offset * 2;

            if node_id != source && node_id != sink {
                capacity.insert((in_node, out_node), 1);
            } else {
                // Source and sink should not be part of the cut
                capacity.insert((in_node, out_node), usize::MAX / 2);
            }
        }

        // Add external edges (infinite capacity, as we only cut nodes, not edges)
        for edge in &self.edges {
            let from_out = edge.source + offset * 2;
            let to_in = edge.target + offset;

            capacity.insert((from_out, to_in), usize::MAX / 2);

            if !self.directed {
                let to_out = edge.target + offset * 2;
                let from_in = edge.source + offset;
                capacity.insert((to_out, from_in), usize::MAX / 2);
            }
        }

        // Run max flow from source_out to sink_in
        let source_transformed = source + offset * 2;
        let sink_transformed = sink + offset;

        let mut residual = capacity;
        let (_, nbrs) = Self::saturate(source_transformed, sink_transformed, &mut residual);

        // Find reachable nodes from source in residual graph
        let reachable = Self::residual_reachable(source_transformed, &residual, &nbrs);

        // Find nodes whose internal edge was saturated (in reachable but out not reachable)
        let result = PySet::empty(py)?;
        for &node_id in self.nodes.keys() {
            if node_id == source || node_id == sink {
                continue; // Don't include source or sink in the cut
            }

            let in_node = node_id + offset;
            let out_node = node_id + offset * 2;

            // If in_node is reachable but out_node is not, this node is in the cut
            if reachable.contains(&in_node) && !reachable.contains(&out_node) {
                result.add(node_id)?;
            }
        }

        Ok(result)
    }

    /// Compute edge connectivity (minimum edge cut)
    ///
    /// Returns the minimum number of edges whose removal disconnects the graph, or for a
    /// directed graph leaves it not strongly connected. Self-loops are never in a cut.
    ///
    /// Disconnected graphs (0) and graphs with a bridge (1) are found first, in linear time,
    /// and the rest by unit-capacity flows (`bridgeless_edge_connectivity`).
    pub fn edge_connectivity(&self) -> PyResult<usize> {
        if self.num_nodes() < 2 {
            return Ok(0);
        }
        if self.directed {
            if !self.is_strongly_connected()? {
                return Ok(0);
            }
        } else {
            if !self.is_connected() {
                return Ok(0);
            }
            // A node with one edge (besides self-loops) is cut off by removing it
            let pendant = self
                .adjacency_list
                .iter()
                .any(|(&node, neighbors)| neighbors.iter().filter(|&&v| v != node).count() == 1);
            if pendant || crate::algorithms::bridges::has_bridges(self)? {
                return Ok(1);
            }
        }

        let mut nodes = self.get_node_ids();
        nodes.sort_unstable();
        let index: FxHashMap<u64, usize> =
            nodes.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let edges: Vec<(usize, usize)> = self
            .edges
            .iter()
            .filter(|e| e.source != e.target)
            .filter_map(|e| Some((*index.get(&e.source)?, *index.get(&e.target)?)))
            .collect();
        Ok(bridgeless_edge_connectivity(
            nodes.len(),
            &edges,
            self.directed,
            usize::MAX,
        ))
    }

    /// Perform a random walk on the graph
    ///
    /// Performs a random walk starting from a given vertex and taking a specified
    /// number of steps. Returns the sequence of vertices visited.
    ///
    /// # Arguments
    /// * `start` - ID of the starting vertex
    /// * `steps` - Number of steps to take
    /// * `mode` - Direction to follow: "out" (default), "in", "all"
    /// * `stuck` - What to do if stuck: "return" (default) or "error"
    /// * `seed` - Optional random seed for reproducibility
    /// * `weighted` - Step to each neighbor with probability proportional to the
    ///   weight of the edges joining them (parallel edges add up)
    ///
    /// # Returns
    /// Vector of vertex IDs of length steps + 1 (including start vertex), shorter if the walk
    /// gets stuck with `stuck="return"`
    #[pyo3(signature = (start, steps, mode="out", stuck="return", seed=None, weighted=false))]
    pub fn random_walk(
        &self,
        start: u64,
        steps: usize,
        mode: &str,
        stuck: &str,
        seed: Option<Seed>,
        weighted: bool,
    ) -> PyResult<Vec<u64>> {
        let seed = seed.map(u64::from);
        if !self.nodes.contains_key(&start) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Start node {} does not exist",
                start
            )));
        }
        if !matches!(mode, "out" | "in" | "all") {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid mode: '{}'. Must be 'out', 'in', or 'all'",
                mode
            )));
        }
        if !matches!(stuck, "return" | "error") {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid stuck: '{}'. Must be 'return' or 'error'",
                stuck
            )));
        }
        let start_id = start;

        let mut rng: ChaCha8Rng = if let Some(s) = seed {
            ChaCha8Rng::seed_from_u64(s)
        } else {
            ChaCha8Rng::from_entropy()
        };

        if weighted {
            return self.weighted_random_walk(start_id, steps, mode, stuck, &mut rng);
        }

        let mut path = vec![start_id];
        let mut current = start_id;

        // node -> the nodes with an edge into it, each once, in adjacency-list order (built once
        // here rather than by scanning every adjacency list at each step)
        let mut incoming: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        if mode != "out" {
            for (&node, neighbors) in &self.adjacency_list {
                for &neighbor in neighbors {
                    let list = incoming.entry(neighbor).or_default();
                    if list.last() != Some(&node) {
                        list.push(node);
                    }
                }
            }
        }
        let incoming_of = |node: u64| incoming.get(&node).map_or(&[][..], Vec::as_slice);

        for _ in 0..steps {
            // Get neighbors based on mode
            let neighbors = match mode {
                "out" => {
                    // Follow outgoing edges
                    if let Some(neighbors) = self.adjacency_list.get(&current) {
                        neighbors.clone()
                    } else {
                        Vec::new()
                    }
                }
                // Follow incoming edges (reverse direction)
                "in" => incoming_of(current).to_vec(),
                "all" => {
                    // Follow edges in both directions (ignore direction)
                    let mut all_neighbors = FxHashSet::default();

                    // Outgoing
                    if let Some(neighbors) = self.adjacency_list.get(&current) {
                        all_neighbors.extend(neighbors);
                    }

                    // Incoming, one at a time (`extend()` would reserve room first, which can
                    // change the set's iteration order and so the walk a seed gives)
                    for &node in incoming_of(current) {
                        all_neighbors.insert(node);
                    }

                    all_neighbors.into_iter().collect()
                }
                _ => unreachable!("mode is validated above"),
            };

            if neighbors.is_empty() {
                // Stuck! Handle according to stuck parameter
                if stuck == "error" {
                    return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                        "Random walk got stuck at vertex with no neighbors".to_string(),
                    ));
                }
                break; // Return partial walk
            }

            // Choose next vertex uniformly at random
            let next = *neighbors.choose(&mut rng).unwrap();
            path.push(next);
            current = next;
        }

        Ok(path)
    }

    /// Perform a random walk on the graph and return edges
    ///
    /// Like random_walk() but returns the sequence of edges traversed instead
    /// of vertices visited.
    ///
    /// # Arguments
    /// * `start` - ID of the starting vertex
    /// * `steps` - Number of steps to take
    /// * `mode` - Direction to follow: "out" (default), "in", "all"
    /// * `stuck` - What to do if stuck: "return" (default) or "error"
    /// * `seed` - Optional random seed for reproducibility
    ///
    /// # Returns
    /// Vector of tuples (edge_id, source_label, target_label) of length steps
    #[pyo3(signature = (start, steps, mode="out", stuck="return", seed=None))]
    pub fn random_edge_walk(
        &self,
        start: u64,
        steps: usize,
        mode: &str,
        stuck: &str,
        seed: Option<Seed>,
    ) -> PyResult<Vec<(u64, u64, u64)>> {
        let seed = seed.map(u64::from);
        // The start is a node ID (Python resolves labels), so digit-only labels aren't mistaken
        // for IDs
        if !self.nodes.contains_key(&start) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Start node {} does not exist",
                start
            )));
        }
        let start_id = start;

        let mut rng: ChaCha8Rng = if let Some(s) = seed {
            ChaCha8Rng::seed_from_u64(s)
        } else {
            ChaCha8Rng::from_entropy()
        };

        let mut edges_traversed = Vec::new();
        let mut current = start_id;

        // The edges each step can take from each node, in edge order, built once here rather
        // than by filtering every edge at each step. An undirected edge is stored once with an
        // arbitrary orientation, so every mode follows any incident edge (otherwise "out" could
        // only walk edges in their insertion direction).
        let (from_source, from_target) = match mode {
            "out" => (true, false),
            "in" => (false, true),
            "all" => (true, true),
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Invalid mode: '{}'. Must be 'out', 'in', or 'all'",
                    mode
                )));
            }
        };
        let (from_source, from_target) = if self.directed {
            (from_source, from_target)
        } else {
            (true, true)
        };
        let mut edges_at: FxHashMap<u64, Vec<&Edge>> = FxHashMap::default();
        for e in &self.edges {
            if from_source {
                edges_at.entry(e.source).or_default().push(e);
            }
            // a self-loop is listed once
            if from_target && !(from_source && e.source == e.target) {
                edges_at.entry(e.target).or_default().push(e);
            }
        }

        for _ in 0..steps {
            let available_edges = edges_at.get(&current).map_or(&[][..], Vec::as_slice);

            if available_edges.is_empty() {
                // Stuck! Handle according to stuck parameter
                match stuck {
                    "return" => break, // Return partial walk
                    "error" => {
                        return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                            "Random walk got stuck at vertex with no outgoing edges".to_string(),
                        ));
                    }
                    _ => {
                        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                            "Invalid stuck: '{}'. Must be 'return' or 'error'",
                            stuck
                        )));
                    }
                }
            }

            // Choose next edge uniformly at random
            let edge = *available_edges.choose(&mut rng).unwrap();

            // Determine next vertex based on mode
            let next = match mode {
                _ if !self.directed => {
                    if edge.source == current {
                        edge.target
                    } else {
                        edge.source
                    }
                }
                "out" => edge.target,
                "in" => edge.source,
                "all" => {
                    if edge.source == current {
                        edge.target
                    } else {
                        edge.source
                    }
                }
                _ => unreachable!(),
            };

            // Store edge as (edge_id, source_id, target_id). For undirected graphs the
            // pair is oriented in the direction actually walked (current -> next).
            if self.directed {
                edges_traversed.push((edge.id, edge.source, edge.target));
            } else {
                edges_traversed.push((edge.id, current, next));
            }
            current = next;
        }

        Ok(edges_traversed)
    }

    /// Topological sort using Kahn's algorithm (BFS-based)
    ///
    /// Returns nodes in topological order such that for every directed edge u -> v,
    /// u appears before v in the ordering. Only works on DAGs (directed acyclic graphs).
    ///
    /// Time complexity: O(V + E)
    /// Space complexity: O(V)
    pub fn get_topological_sort_order(&self) -> PyResult<Vec<u64>> {
        // Check if graph is directed
        if !self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Topological sort only works on directed graphs",
            ));
        }

        // Handle empty graph
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }

        let n = self.nodes.len();
        let slots = NodeSlots::new(self);
        let mut in_degree = vec![0usize; slots.len];
        for neighbors in self.adjacency_list.values() {
            for &target in neighbors {
                in_degree[slots.slot(target)] += 1;
            }
        }

        // Kahn's algorithm, `result` serving as the queue: the nodes with no incoming edge
        // first, then each node once its last incoming edge is taken away
        let mut result: Vec<u64> = Vec::with_capacity(n);
        result.extend(
            self.nodes
                .keys()
                .filter(|&&id| in_degree[slots.slot(id)] == 0),
        );
        let mut head = 0;
        while let Some(&node) = result.get(head) {
            head += 1;
            if let Some(neighbors) = self.adjacency_list.get(&node) {
                for &target in neighbors {
                    let degree = &mut in_degree[slots.slot(target)];
                    *degree -= 1;
                    if *degree == 0 {
                        result.push(target);
                    }
                }
            }
        }

        // Check if all nodes were processed (cycle detection)
        if result.len() != n {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Graph contains a cycle - not a DAG. Processed {} of {} nodes",
                result.len(),
                n
            )));
        }

        // Return node IDs directly
        Ok(result)
    }

    /// Calculate Burt's constraint for each vertex
    ///
    /// Burt's constraint measures the extent to which a vertex's neighbors are
    /// connected to each other, indicating lack of structural holes. Higher values
    /// indicate more redundant contacts and less brokerage opportunity.
    ///
    /// Formula: C_i = Σ_j (p_ij + Σ_q p_iq * p_qj)²
    /// where p_ij = (a_ij + a_ji) / Σ_k (a_ik + a_ki) are proportional tie strengths
    ///
    /// Returns None for isolated vertices (no connections)
    #[inline]
    #[pyo3(signature = (weights=None))]
    pub fn constraint(&self, weights: Option<&str>) -> PyResult<FxHashMap<u64, Option<f64>>> {
        // Edge weight: the weight field by default (or for "weight"), else the named numeric
        // attribute; anything missing counts as 1.0
        let weight_of = |edge: &Edge| -> f64 {
            match weights {
                None | Some("weight") => edge.weight.unwrap_or(1.0),
                Some(name) => edge
                    .attributes
                    .as_ref()
                    .and_then(|attrs| {
                        Python::with_gil(|py| {
                            attrs
                                .bind(py)
                                .get_item(name)
                                .ok()
                                .flatten()
                                .and_then(|v| v.extract::<f64>().ok())
                        })
                    })
                    .unwrap_or(1.0),
            }
        };

        // Each node's neighbors ignoring direction (in- and out-neighbors, as in NetworkX's
        // `all_neighbors()`; a self-loop makes a node its own neighbor), by slot, with the
        // mutual tie strength m(u, v) = a_uv + a_vu, where a_uv is the total weight of the
        // edges u -> v (an undirected edge counts in both orientations, a self-loop once)
        let slots = NodeSlots::new(self);
        let len = slots.len;
        let mut arcs: Vec<(u32, u32, f64)> = Vec::with_capacity(2 * self.edges.len());
        for edge in &self.edges {
            let (s, t) = (
                slots.slot(edge.source) as u32,
                slots.slot(edge.target) as u32,
            );
            let w = weight_of(edge);
            if s == t {
                arcs.push((s, s, 2.0 * w));
            } else {
                let m = if self.directed { w } else { 2.0 * w };
                arcs.push((s, t, m));
                arcs.push((t, s, m));
            }
        }
        let mut start = vec![0usize; len + 1];
        for &(s, _, _) in &arcs {
            start[s as usize + 1] += 1;
        }
        for i in 0..len {
            start[i + 1] += start[i];
        }
        let mut fill = start[..len].to_vec();
        let mut row: Vec<(u32, f64)> = vec![(0, 0.0); arcs.len()];
        for &(s, t, m) in &arcs {
            row[fill[s as usize]] = (t, m);
            fill[s as usize] += 1;
        }
        drop(arcs);
        // Sort each list and merge the entries for parallel edges
        let mut write = 0;
        for i in 0..len {
            let (lo, hi) = (start[i], start[i + 1]);
            row[lo..hi].sort_unstable_by_key(|&(t, _)| t);
            start[i] = write;
            for k in lo..hi {
                if write > start[i] && row[write - 1].0 == row[k].0 {
                    row[write - 1].1 += row[k].1;
                } else {
                    row[write] = row[k];
                    write += 1;
                }
            }
        }
        start[len] = write;
        row.truncate(write);

        // Proportional tie strength p_uv = m(u, v) / Σ_w m(u, w), in place of m
        let mut scale = vec![0.0f64; len];
        for i in 0..len {
            let list = &mut row[start[i]..start[i + 1]];
            scale[i] = list.iter().map(|&(_, m)| m).sum();
            let total = scale[i];
            list.iter_mut()
                .for_each(|e| e.1 = if total == 0.0 { 0.0 } else { e.1 / total });
        }

        // C_u = Σ_v (p_uv + Σ_w p_uw · p_wv)², over u's neighbors v and w (as in Burt 1992 and
        // NetworkX). Undefined for isolated nodes (a self-loop alone doesn't count as a tie,
        // matching NetworkX) and for nodes whose ties all weigh 0. The inner sums gather in
        // `local`, over the lists of u's neighbors, with `member` marking u's own.
        let mut local = vec![0.0f64; len];
        let mut member = vec![false; len];
        let mut result = FxHashMap::with_capacity_and_hasher(self.nodes.len(), Default::default());
        for &u in self.nodes.keys() {
            let i = slots.slot(u);
            let n_u = &row[start[i]..start[i + 1]];
            if !n_u.iter().any(|&(v, _)| v as usize != i) || scale[i] == 0.0 {
                result.insert(u, None);
                continue;
            }
            for &(v, p) in n_u {
                local[v as usize] = p;
                member[v as usize] = true;
            }
            for &(w, p_uw) in n_u {
                for &(v, p_wv) in &row[start[w as usize]..start[w as usize + 1]] {
                    if member[v as usize] {
                        local[v as usize] += p_uw * p_wv;
                    }
                }
            }
            let c: f64 = n_u.iter().map(|&(v, _)| local[v as usize].powi(2)).sum();
            for &(v, _) in n_u {
                member[v as usize] = false;
            }
            result.insert(u, Some(c));
        }

        Ok(result)
    }

    /// Count the number of walks of a specific length between all pairs of nodes.
    ///
    /// A walk is a sequence of nodes where each adjacent pair is connected by an edge.
    /// Walks can repeat edges and nodes. The number of walks of length k from node i
    /// to node j equals the (i,j) entry of A^k where A is the adjacency matrix.
    ///
    /// # Arguments
    /// * `walk_length` - Non-negative integer representing the number of edges in the walk
    ///
    /// # Returns
    /// Nested HashMap: outer key = source node label, inner key = target node label,
    /// inner value = number of walks of length `walk_length` from source to target
    ///
    /// # Time Complexity
    /// O(V × k × (V + E)) by stepping each node's walk counts along the edges k times, or
    /// O(V³ × log k) by repeated squaring of the adjacency matrix when that is cheaper (long
    /// walks on dense graphs). Counts above u64::MAX saturate at u64::MAX either way.
    #[inline]
    pub fn count_walks(&self, walk_length: usize) -> PyResult<FxHashMap<u64, FxHashMap<u64, u64>>> {
        // Get sorted list of node IDs for consistent matrix indexing
        let n = self.num_nodes();
        let mut node_ids = Vec::with_capacity(n);
        node_ids.extend(self.nodes.keys().copied());
        node_ids.sort_unstable();

        // Create node_id -> matrix index mapping
        let mut id_to_idx = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (idx, &node_id) in node_ids.iter().enumerate() {
            id_to_idx.insert(node_id, idx);
        }

        // Edge multiplicities as an n × n row-major matrix; an undirected edge counts both ways
        // (so an undirected self-loop counts 2)
        let mut adj = vec![0u64; n * n];
        for edge in &self.edges {
            if self.deleted_edge_ids.contains(&edge.id) {
                continue;
            }
            let s = id_to_idx[&edge.source];
            let t = id_to_idx[&edge.target];
            adj[s * n + t] += 1;
            if !self.directed {
                adj[t * n + s] += 1;
            }
        }

        let counts = walk_counts(&adj, n, walk_length);

        // Convert result matrix to nested HashMap with node IDs
        let mut result = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (i, &source_id) in node_ids.iter().enumerate() {
            let mut target_map = FxHashMap::with_capacity_and_hasher(n, Default::default());
            let row = &counts[i * n..(i + 1) * n];
            for (&target_id, &count) in node_ids.iter().zip(row) {
                target_map.insert(target_id, count);
            }
            result.insert(source_id, target_map);
        }

        Ok(result)
    }

    /// Compute a spanner of the graph with the given stretch
    ///
    /// A spanner is a sparse subgraph that approximates distances in the original graph.
    /// For any pair of nodes u, v: distance_H(u,v) <= stretch * distance_G(u,v)
    ///
    /// Convert directed graph to undirected by making all edges bidirectional
    ///
    /// Creates a new graph with the same nodes but converts directed edges to undirected.
    /// If the graph is already undirected, returns a copy.
    ///
    /// # Returns
    /// A new undirected Graph
    pub fn to_undirected(&self, py: Python) -> PyResult<Graph> {
        let mut result = Graph::new(false, self.weighted);

        // Copy all nodes
        for (node_id, node) in &self.nodes {
            let label = node.label.clone();
            let attrs = copy_attrs(py, &node.attributes);
            let mut node_obj = Node::new(*node_id, label, attrs);
            node_obj.types = node.types;
            node_obj.time = node.time.clone();
            result.add_node(node_obj)?;
        }

        // Copy all edges (removing directedness). A directed edge merges with an earlier one
        // the other way that is the same edge (the same edge key, or else the same time), one
        // for one, so a pair's parallel edges in one direction all stay. The counts are of
        // the edges kept in each direction, ends in ID order first, not yet merged with one.
        let mut unmatched: FxHashMap<((u64, u64), Sameness), (usize, usize)> = FxHashMap::default();

        for edge in &self.edges {
            if self.directed && edge.source != edge.target {
                let forward = edge.source < edge.target;
                let pair = if forward {
                    (edge.source, edge.target)
                } else {
                    (edge.target, edge.source)
                };
                let same = self.sameness(py, edge, true)?;
                let counts = unmatched.entry((pair, same)).or_default();
                let (mine, theirs) = if forward {
                    (&mut counts.0, &mut counts.1)
                } else {
                    (&mut counts.1, &mut counts.0)
                };
                if *theirs > 0 {
                    *theirs -= 1;
                    continue;
                }
                *mine += 1;
            }

            let weight = edge.weight;
            let attrs = copy_attrs(py, &edge.attributes);
            // The kept edge keeps its ID, time and edge key
            let mut edge_obj = Edge::new(edge.id, edge.source, edge.target, weight, attrs);
            edge_obj.types = edge.types;
            edge_obj.time = edge.time.clone();
            edge_obj.key = edge.key.clone();
            result.add_edge(edge_obj)?;
        }

        Ok(result)
    }

    /// Convert undirected graph to directed by creating both directions for each edge
    ///
    /// Creates a new graph with the same nodes but converts undirected edges to directed
    /// by creating both directions (u->v and v->u) for each edge.
    /// If the graph is already directed, returns a copy.
    ///
    /// # Returns
    /// A new directed Graph
    pub fn to_directed(&self, py: Python) -> PyResult<Graph> {
        let mut result = Graph::new(true, self.weighted);

        // Copy all nodes
        for (node_id, node) in &self.nodes {
            let label = node.label.clone();
            let attrs = copy_attrs(py, &node.attributes);
            let mut node_obj = Node::new(*node_id, label, attrs);
            node_obj.types = node.types;
            node_obj.time = node.time.clone();
            result.add_node(node_obj)?;
        }

        // Copy all edges in their stored direction, keeping their IDs, times and edge key
        for edge in &self.edges {
            let attrs = copy_attrs(py, &edge.attributes);
            let mut copy = Edge::new(edge.id, edge.source, edge.target, edge.weight, attrs);
            copy.types = edge.types;
            copy.time = edge.time.clone();
            copy.key = edge.key.clone();
            result.add_edge(copy)?;
        }

        // If originally undirected, add the reverse direction too, at the same time. These are
        // new edges, added after all the originals so their fresh IDs can't collide with a kept
        // one
        if !self.directed {
            for edge in &self.edges {
                let attrs = copy_attrs(py, &edge.attributes);
                let mut back = Edge::new(0, edge.target, edge.source, edge.weight, attrs);
                back.types = edge.types;
                back.time = edge.time.clone();
                back.key = edge.key.clone();
                result.add_edge(back)?;
            }
        }

        Ok(result)
    }

    /// Reverse the direction of all edges in a directed graph
    ///
    /// Creates a new graph with all edge directions reversed.
    /// For undirected graphs, returns a copy (no change in structure).
    ///
    /// # Returns
    /// A new Graph with reversed edges
    pub fn reverse(&self, py: Python) -> PyResult<Graph> {
        let mut result = Graph::new(self.directed, self.weighted);

        // Copy all nodes
        for (node_id, node) in &self.nodes {
            let label = node.label.clone();
            let attrs = copy_attrs(py, &node.attributes);
            let mut node_obj = Node::new(*node_id, label, attrs);
            node_obj.types = node.types;
            node_obj.time = node.time.clone();
            result.add_node(node_obj)?;
        }

        // Copy edges with reversed direction (if directed), keeping their IDs, times and edge key
        for edge in &self.edges {
            let weight = edge.weight;
            let attrs = copy_attrs(py, &edge.attributes);
            let (source, target) = if self.directed {
                (edge.target, edge.source)
            } else {
                (edge.source, edge.target)
            };
            let mut edge_obj = Edge::new(edge.id, source, target, weight, attrs);
            edge_obj.types = edge.types;
            edge_obj.time = edge.time.clone();
            edge_obj.key = edge.key.clone();
            result.add_edge(edge_obj)?;
        }

        Ok(result)
    }

    /// Return the complement of the graph
    ///
    /// Creates a new graph with the same nodes but complementary edges:
    /// - Edges NOT in the original graph become edges in the complement
    /// - Edges in the original graph are NOT in the complement
    /// - Self-loops are never included in the complement
    ///
    /// For directed graphs, complements all possible directed edges.
    /// For undirected graphs, complements all possible undirected edges.
    ///
    /// # Returns
    /// A new Graph with complementary edges (no attributes on new edges)
    pub fn complement(&self, py: Python) -> PyResult<Graph> {
        let mut result = Graph::new(self.directed, self.weighted);

        // Copy all nodes (with attributes)
        for (node_id, node) in &self.nodes {
            let label = node.label.clone();
            let attrs = copy_attrs(py, &node.attributes);
            let mut node_obj = Node::new(*node_id, label, attrs);
            node_obj.types = node.types;
            result.add_node(node_obj)?;
        }

        // Build set of existing edges for fast lookup
        let mut existing_edges: FxHashSet<(u64, u64)> = FxHashSet::default();
        for edge in &self.edges {
            if self.directed {
                existing_edges.insert((edge.source, edge.target));
            } else {
                // For undirected, normalize the pair
                let pair = if edge.source < edge.target {
                    (edge.source, edge.target)
                } else {
                    (edge.target, edge.source)
                };
                existing_edges.insert(pair);
            }
        }

        // Add all edges that don't exist in the original graph
        let node_ids: Vec<u64> = self.nodes.keys().copied().collect();
        for &source in &node_ids {
            for &target in &node_ids {
                // Skip self-loops
                if source == target {
                    continue;
                }

                if self.directed {
                    // For directed graphs, check each direction separately
                    if !existing_edges.contains(&(source, target)) {
                        let weight = if self.weighted { Some(1.0) } else { None };
                        let edge_obj = Edge::new(0, source, target, weight, None);
                        result.add_edge(edge_obj)?;
                    }
                } else {
                    // For undirected graphs, only check one direction to avoid duplicates
                    if source < target {
                        let pair = (source, target);
                        if !existing_edges.contains(&pair) {
                            let weight = if self.weighted { Some(1.0) } else { None };
                            let edge_obj = Edge::new(0, source, target, weight, None);
                            result.add_edge(edge_obj)?;
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    /// # Arguments
    /// * `stretch` - Maximum distance approximation factor (must be >= 1.0)
    /// * `weight` - Optional edge attribute name to use as weight
    /// * `seed` - Accepted for compatibility; the greedy algorithm doesn't use it
    ///
    /// # Returns
    /// A new Graph with the same nodes but a subset of edges
    ///
    /// # Algorithm
    /// The greedy spanner: edges in weight order, each kept unless the spanner so far joins its
    /// ends within `stretch` times its weight, tested by a Dijkstra search cut off at that bound
    #[pyo3(signature = (stretch, weight=None, seed=None))]
    pub fn spanner(
        &self,
        py: Python,
        stretch: f64,
        weight: Option<String>,
        seed: Option<Seed>,
    ) -> PyResult<Graph> {
        let _ = seed;
        // Validate input
        if stretch < 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "stretch must be at least 1.0",
            ));
        }

        // Only works on undirected simple graphs
        if self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "spanner only works on undirected graphs",
            ));
        }

        // Initialize spanner with all nodes, no edges
        let mut spanner = Graph::new(false, false);

        // Copy all nodes
        let mut index: FxHashMap<u64, usize> = FxHashMap::default();
        for (node_id, node) in &self.nodes {
            index.insert(*node_id, index.len());
            let label = node.label.clone();
            let attrs = copy_attrs(py, &node.attributes);
            let mut node_obj = Node::new(*node_id, label, attrs);
            node_obj.types = node.types;
            node_obj.time = node.time.clone();
            spanner.add_node(node_obj)?;
        }

        // The named attribute, which every edge must hold ("weight" falls back to the weight
        // field, where weighted graphs keep it); 1.0 for every edge without `weight_attr=`
        crate::utils::check_named_edge_weights(self, weight.as_deref(), "weight_attr")?;
        let weights: Vec<f64> = self
            .edges
            .iter()
            .map(|e| match weight {
                Some(ref w) => crate::utils::named_edge_weight(py, e, w).unwrap_or(1.0),
                None => 1.0,
            })
            .collect();
        if weights.iter().any(|&w| w < 0.0) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "spanner needs non-negative edge weights",
            ));
        }

        // Edges by weight, in their own order on ties
        let mut order: Vec<usize> = (0..self.edges.len()).collect();
        order.sort_by(|&a, &b| weights[a].total_cmp(&weights[b]));

        let n = index.len();
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut dist = vec![f64::INFINITY; n];
        let mut reached: Vec<usize> = Vec::new();
        let mut heap = std::collections::BinaryHeap::new();
        for k in order {
            let edge = &self.edges[k];
            let edge_weight = weights[k];
            let (u, v) = (index[&edge.source], index[&edge.target]);
            let limit = stretch * edge_weight;

            // Distance from u to v in the spanner so far, by a Dijkstra search that stops once
            // it passes the limit (anything beyond counts as infinite). The spanner's weights are
            // finite and non-negative, so the distances order as their bit patterns do.
            dist[u] = 0.0;
            reached.push(u);
            heap.push(std::cmp::Reverse((0f64.to_bits(), u)));
            while let Some(std::cmp::Reverse((bits, x))) = heap.pop() {
                let d = f64::from_bits(bits);
                if d > dist[x] {
                    continue;
                }
                if x == v || d > limit {
                    break;
                }
                for &(y, w) in &adj[x] {
                    let through = d + w;
                    if through < dist[y] {
                        if dist[y] == f64::INFINITY {
                            reached.push(y);
                        }
                        dist[y] = through;
                        heap.push(std::cmp::Reverse((through.to_bits(), y)));
                    }
                }
            }
            let current_dist = dist[v];
            heap.clear();
            for x in reached.drain(..) {
                dist[x] = f64::INFINITY;
            }

            if current_dist > limit {
                let attrs = copy_attrs(py, &edge.attributes);
                let mut edge_obj = Edge::new(0, edge.source, edge.target, Some(edge_weight), attrs);
                edge_obj.types = edge.types;
                edge_obj.time = edge.time.clone();
                edge_obj.key = edge.key.clone();
                spanner.add_edge(edge_obj)?;
                adj[u].push((v, edge_weight));
                adj[v].push((u, edge_weight));
            }
        }

        Ok(spanner)
    }

    /// Get k-core decomposition (coreness for each node)
    /// k-core is maximal subgraph where all nodes have degree >= k
    /// Coreness is the highest k for which a node belongs to the k-core
    ///
    /// A node's degree counts every edge end at it: parallel edges count separately, a
    /// self-loop counts twice, and on a directed graph in- and out-edges both count (the
    /// convention of NetworkX's `core_number` and igraph's `coreness(mode="all")`).
    ///
    /// Batagelj and Zaversnik's bin-sort algorithm, O(n + m). (This used to peel the
    /// minimum-degree nodes one round at a time, scanning every remaining node per round,
    /// O(n^2) on a long path; on directed graphs it counted only out-edges but lowered the
    /// degrees of successors, so its results matched no definition.)
    #[inline]
    pub fn get_coreness(&self) -> FxHashMap<u64, usize> {
        let ids = self.sorted_node_ids();
        let n = ids.len();
        let position: FxHashMap<u64, usize> =
            ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        // Every edge end, as neighbor lists over positions
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
        for edge in &self.edges {
            let (Some(&s), Some(&t)) = (position.get(&edge.source), position.get(&edge.target))
            else {
                continue;
            };
            neighbors[s].push(t);
            neighbors[t].push(s);
        }
        let mut degree: Vec<usize> = neighbors.iter().map(|list| list.len()).collect();

        // Nodes sorted by degree (bin sort): `bin_start[d]` is where degree d starts in `order`
        let max_degree = degree.iter().copied().max().unwrap_or(0);
        let mut bin_start = vec![0usize; max_degree + 2];
        for &d in &degree {
            bin_start[d + 1] += 1;
        }
        for d in 0..=max_degree {
            bin_start[d + 1] += bin_start[d];
        }
        let mut fill = bin_start.clone();
        let mut order = vec![0usize; n];
        let mut place = vec![0usize; n];
        for v in 0..n {
            place[v] = fill[degree[v]];
            order[place[v]] = v;
            fill[degree[v]] += 1;
        }

        // Peel in degree order; a neighbor with a higher degree loses one and moves to the
        // front of its bin, which keeps `order` sorted
        for i in 0..n {
            let v = order[i];
            for k in 0..neighbors[v].len() {
                let u = neighbors[v][k];
                if degree[u] > degree[v] {
                    let du = degree[u];
                    let pu = place[u];
                    let pw = bin_start[du];
                    let w = order[pw];
                    if u != w {
                        place[u] = pw;
                        place[w] = pu;
                        order[pu] = w;
                        order[pw] = u;
                    }
                    bin_start[du] += 1;
                    degree[u] -= 1;
                }
            }
        }
        ids.iter()
            .enumerate()
            .map(|(i, &id)| (id, degree[i]))
            .collect()
    }

    /// Get local clustering coefficient for each node
    /// Clustering coefficient measures the degree to which nodes cluster together
    /// For a node: C(v) = (number of triangles through v) / (number of possible triangles)
    /// = (number of edges between neighbors) / (k * (k-1) / 2)
    /// where k is the degree of v
    /// Returns 0.0 for nodes with degree < 2
    ///
    /// OPTIMIZED: Uses pre-computed triangle counts instead of recounting edges
    #[inline]
    fn get_clustering_coefficient(&self) -> FxHashMap<u64, f64> {
        // Use the optimized version from algorithms::structural
        let clustering_opt = crate::algorithms::structural::local_clustering_coefficient(self);

        // Preallocate result HashMap with exact capacity needed
        let n = clustering_opt.len();
        let mut result = FxHashMap::with_capacity_and_hasher(n, Default::default());

        // Convert Option<f64> to f64, mapping None to 0.0
        for (node_id, opt_coeff) in clustering_opt {
            result.insert(node_id, opt_coeff.unwrap_or(0.0));
        }

        result
    }

    /// Get average clustering coefficient for the graph
    /// Returns the mean of all node clustering coefficients
    #[inline]
    fn get_avg_clustering_coefficient(&self) -> f64 {
        let clustering = self.get_clustering_coefficient();

        if clustering.is_empty() {
            return 0.0;
        }

        let n = clustering.len() as f64;
        let inv_n = 1.0 / n;
        let sum: f64 = clustering.values().sum();
        sum * inv_n
    }

    /// Get edge clustering coefficient for specified edges
    ///
    /// Edge clustering coefficient C^(k)_ij measures how clustered an edge's
    /// neighborhood is based on k-cycles it participates in.
    ///
    /// For k=3 (triangles):
    ///   - z^(3)_ij = number of triangles containing edge (i,j)
    ///   - s^(3)_ij = min(d_i - 1, d_j - 1) (maximum possible triangles)
    ///   - C^(3)_ij = (z^(3)_ij + offset) / s^(3)_ij (if normalize=true)
    ///
    /// For k=4 (4-cycles):
    ///   - z^(4)_ij = number of 4-cycles containing edge (i,j)
    ///   - s^(4)_ij = (d_i - 1)(d_j - 1) (maximum possible 4-cycles)
    ///   - C^(4)_ij = (z^(4)_ij + offset) / s^(4)_ij (if normalize=true)
    ///
    /// # Arguments
    /// * edge_ids - Vector of edge IDs to compute coefficient for (empty = all edges)
    /// * k - Cycle size (3 or 4)
    /// * normalize - Whether to normalize by maximum possible cycles s^(k)
    /// * offset - Whether to add 1 to cycle count (original definition uses offset=true)
    ///
    /// # Returns
    /// HashMap mapping edge_id -> clustering coefficient
    ///
    /// # Reference
    /// Radicchi et al. "Defining and identifying communities in networks" PNAS 101, 2658 (2004)
    fn get_edge_clustering_coefficient(
        &self,
        edge_ids: Vec<u64>,
        k: usize,
        normalize: bool,
        offset: bool,
    ) -> PyResult<FxHashMap<u64, f64>> {
        // Validate k parameter
        if k != 3 && k != 4 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "k must be 3 or 4",
            ));
        }

        // Build neighbor sets for efficient lookup
        let neighbor_sets: FxHashMap<u64, FxHashSet<u64>> = self
            .adjacency_list
            .iter()
            .map(|(&node, neighbors)| (node, neighbors.iter().copied().collect()))
            .collect();

        // Determine which edges to process
        let edges_to_process: Vec<&Edge> = if edge_ids.is_empty() {
            self.edges.iter().collect()
        } else {
            let edge_id_set: FxHashSet<u64> = edge_ids.iter().copied().collect();
            self.edges
                .iter()
                .filter(|e| edge_id_set.contains(&e.id))
                .collect()
        };

        let mut result = FxHashMap::default();

        for edge in edges_to_process {
            let i = edge.source;
            let j = edge.target;

            // Get degrees
            let d_i = self.degree(i);
            let d_j = self.degree(j);

            // Get neighbors (excluding the edge endpoints from each other's neighbor list)
            let neighbors_i = neighbor_sets.get(&i).cloned().unwrap_or_default();
            let neighbors_j = neighbor_sets.get(&j).cloned().unwrap_or_default();

            let coeff = if k == 3 {
                // Count triangles: common neighbors of i and j
                let common_neighbors: FxHashSet<_> =
                    neighbors_i.intersection(&neighbors_j).copied().collect();

                let mut z = common_neighbors.len() as f64;
                if offset {
                    z += 1.0;
                }

                if normalize {
                    // s^(3) = min(d_i - 1, d_j - 1)
                    let s = (d_i.saturating_sub(1)).min(d_j.saturating_sub(1)) as f64;
                    if s > 0.0 {
                        z / s
                    } else {
                        0.0
                    }
                } else {
                    z
                }
            } else {
                // k == 4: Count 4-cycles
                // A 4-cycle through edge (i,j) has form: i -> a -> j -> b -> i
                // where a ∈ neighbors(i), b ∈ neighbors(j), and a != j, b != i
                // We need a and b to be connected

                let mut cycle_count = 0;

                // For each neighbor a of i (excluding j)
                for &a in &neighbors_i {
                    if a == j {
                        continue;
                    }

                    // For each neighbor b of j (excluding i)
                    for &b in &neighbors_j {
                        if b == i || b == a {
                            continue;
                        }

                        // Check if a and b are connected
                        if let Some(a_neighbors) = neighbor_sets.get(&a) {
                            if a_neighbors.contains(&b) {
                                cycle_count += 1;
                            }
                        }
                    }
                }

                // Each 4-cycle is counted once in the above loop
                let mut z = cycle_count as f64;
                if offset {
                    z += 1.0;
                }

                if normalize {
                    // s^(4) = (d_i - 1)(d_j - 1)
                    let s = (d_i.saturating_sub(1) * d_j.saturating_sub(1)) as f64;
                    if s > 0.0 {
                        z / s
                    } else {
                        0.0
                    }
                } else {
                    z
                }
            };

            result.insert(edge.id, coeff);
        }

        Ok(result)
    }

    /// Get HITS authority scores
    /// Hyperlink-Induced Topic Search algorithm for directed graphs
    /// Authority score: sum of hub scores of nodes pointing to this node
    /// Returns HashMap of node -> authority score
    #[inline]
    #[pyo3(signature = (max_iter, tol, weighted=false))]
    fn get_authority_centrality(
        &self,
        max_iter: usize,
        tol: f64,
        weighted: bool,
    ) -> PyResult<FxHashMap<u64, f64>> {
        let (authorities, _) = self.compute_hits(max_iter, tol, weighted)?;
        Ok(authorities)
    }

    /// Get HITS hub scores
    /// Hub score: sum of authority scores of nodes this node points to
    /// Returns HashMap of node -> hub score
    #[inline]
    #[pyo3(signature = (max_iter, tol, weighted=false))]
    fn get_hub_centrality(
        &self,
        max_iter: usize,
        tol: f64,
        weighted: bool,
    ) -> PyResult<FxHashMap<u64, f64>> {
        let (_, hubs) = self.compute_hits(max_iter, tol, weighted)?;
        Ok(hubs)
    }

    /// Get eigenvector centrality
    /// Standard eigenvector centrality: principal eigenvector of adjacency matrix
    /// x = A * x (power iteration method)
    /// Measures importance based on connections to other important nodes
    ///
    /// Optimized implementation using dense arrays instead of HashMaps for better cache locality
    ///
    /// Returns the scores and whether the iteration converged within `max_iter` rounds.
    #[inline]
    fn get_eigen_centrality(&self, max_iter: usize, tol: f64) -> (FxHashMap<u64, f64>, bool) {
        let n = self.num_nodes();
        if n == 0 {
            return (FxHashMap::default(), true);
        }

        // Special case: single node
        if n == 1 {
            return (self.nodes.keys().map(|&id| (id, 1.0)).collect(), true);
        }

        // Create node_id -> index mapping for dense array access
        let node_ids: Vec<u64> = self.nodes.keys().copied().collect();
        let mut node_to_idx: FxHashMap<u64, usize> = FxHashMap::default();
        node_to_idx.reserve(n);
        for (idx, &id) in node_ids.iter().enumerate() {
            node_to_idx.insert(id, idx);
        }

        // Build neighbor list using indices for cache-friendly access
        // Preallocate capacity for better performance
        let mut neighbor_indices: Vec<Vec<usize>> = Vec::with_capacity(n);
        for _ in 0..n {
            neighbor_indices.push(Vec::with_capacity(8)); // Typical degree estimate
        }
        for (&node_id, neighbors) in &self.adjacency_list {
            if let Some(&node_idx) = node_to_idx.get(&node_id) {
                for &neighbor_id in neighbors {
                    if let Some(&neighbor_idx) = node_to_idx.get(&neighbor_id) {
                        neighbor_indices[node_idx].push(neighbor_idx);
                    }
                }
            }
        }

        // Power iteration on (A + I), as NetworkX does. A + I has the same eigenvectors as A,
        // but the shift breaks the tie between eigenvalues λ and -λ on bipartite graphs (trees,
        // stars, even cycles): the unwanted component shrinks by (λ - 1)/(λ + 1) per round. A
        // tiny shift (it used to be 0.01) leaves that ratio near 1, so the scores kept
        // oscillating and 100 rounds stopped far from the answer (star hub 0.645 vs 0.707)
        let shift = 1.0;

        let mut centrality = vec![1.0; n];
        let mut new_centrality = vec![0.0; n];
        let mut converged = false;

        for _iter in 0..max_iter {
            // Matrix-vector multiply: new = (A + εI) * centrality
            // Reset array using fast fill operation
            new_centrality.fill(0.0);

            for node_idx in 0..n {
                let mut sum = shift * centrality[node_idx]; // Diagonal shift term
                for &neighbor_idx in &neighbor_indices[node_idx] {
                    sum += centrality[neighbor_idx];
                }
                new_centrality[node_idx] = sum;
            }

            // Normalize using L2 norm
            let norm: f64 = new_centrality.iter().map(|&v| v * v).sum::<f64>().sqrt();

            if norm < 1e-10 {
                // Converged to zero (disconnected or DAG), use uniform
                let uniform_value = 1.0 / (n as f64).sqrt();
                centrality.fill(uniform_value);
                converged = true;
                break;
            }

            // Normalize and check convergence using L1 norm
            // Use multiplication instead of division (3-4× faster)
            let inv_norm = 1.0 / norm;
            let delta: f64 = new_centrality
                .iter_mut()
                .zip(centrality.iter())
                .map(|(new, &old)| {
                    *new *= inv_norm;
                    (*new - old).abs()
                })
                .sum();

            // Swap arrays (no allocation)
            std::mem::swap(&mut centrality, &mut new_centrality);

            if delta < tol {
                converged = true;
                break;
            }
        }

        // Convert back to HashMap with node IDs
        let scores = node_ids
            .iter()
            .enumerate()
            .map(|(idx, &node_id)| (node_id, centrality[idx]))
            .collect();
        (scores, converged)
    }

    /// Get Bonacich power centrality
    /// Computes centrality based on: c(α, β) = α(I - βA)^(-1) A 1
    /// β > 0: cooperative relations (powerful neighbors increase power)
    /// β < 0: competitive relations (weak neighbors increase power)
    /// β = 1/λ_max: equivalent to eigenvector centrality
    /// Solved by fixed-point sweeps when |β| is below 1/λ_max, otherwise by dense LU
    /// Returns empty HashMap if matrix is singular
    #[inline]
    fn get_bonacich_power_centrality(&self, beta: f64, normalized: bool) -> FxHashMap<u64, f64> {
        let n = self.num_nodes();
        if n == 0 {
            return FxHashMap::default();
        }

        // Create node ID to index mapping
        let mut node_ids = Vec::with_capacity(n);
        node_ids.extend(self.nodes.keys().copied());

        let mut _node_to_idx = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (idx, &id) in node_ids.iter().enumerate() {
            _node_to_idx.insert(id, idx);
        }

        // Rows of A, each neighbor once
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (&node, neighbors) in &self.adjacency_list {
            let row = &mut rows[_node_to_idx[&node]];
            row.extend(neighbors.iter().map(|neighbor| _node_to_idx[neighbor]));
            row.sort_unstable();
            row.dedup();
        }

        // x = A 1 + β A x converges when β A has spectral radius below 1, which is also
        // the regime where the solve is well-conditioned; Gauss–Seidel is used when β A is
        // nonnegative. Otherwise, or if the sweeps stall, solve (I - β A) x = A 1 by LU.
        let a_ones: Vec<f64> = rows.iter().map(|row| row.len() as f64).collect();
        let m: Vec<Vec<(usize, f64)>> = rows
            .iter()
            .map(|row| row.iter().map(|&j| (j, beta)).collect())
            .collect();
        let order: Vec<usize> = (0..n).collect();
        let sweep_cost = n + rows.iter().map(Vec::len).sum::<usize>();
        let budget = crate::algorithms::sparse_solve::dense_budget(n, sweep_cost, 20);
        let solution = match crate::algorithms::sparse_solve::fixed_point(
            &m,
            &a_ones,
            &order,
            beta >= 0.0,
            budget,
        ) {
            Some(x) => na::DVector::from_vec(x),
            None => {
                let mut i_minus_beta_a = na::DMatrix::<f64>::identity(n, n);
                for (i, row) in rows.iter().enumerate() {
                    for &j in row {
                        i_minus_beta_a[(i, j)] -= beta;
                    }
                }
                let lu = i_minus_beta_a.lu();
                if !lu.is_invertible() {
                    // Matrix is singular, return empty map
                    return FxHashMap::default();
                }
                match lu.solve(&na::DVector::from_vec(a_ones)) {
                    Some(sol) => sol,
                    None => return FxHashMap::default(),
                }
            }
        };

        // Extract centrality scores
        let mut centrality = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (idx, &id) in node_ids.iter().enumerate() {
            centrality.insert(id, solution[idx]);
        }

        // Normalize
        if normalized {
            // Sum normalization: scores sum to 1
            let sum: f64 = centrality.values().sum();
            if sum.abs() > 1e-10 {
                let inv_sum = 1.0 / sum;
                for val in centrality.values_mut() {
                    *val *= inv_sum;
                }
            }
        } else {
            // L2 normalization: sqrt(sum of squares) = sqrt(n)
            // So that middle centrality = 1
            let sum_squares: f64 = centrality.values().map(|&v| v * v).sum();
            if sum_squares > 1e-10 {
                let scale = (n as f64 / sum_squares).sqrt();
                for val in centrality.values_mut() {
                    *val *= scale;
                }
            }
        }

        centrality
    }

    /// Get Katz centrality
    /// Measures node influence based on weighted walks from all other nodes
    /// x = alpha * A^T * x + beta
    /// where alpha is attenuation (must be < 1/lambda_max), beta is bias vector
    /// For directed graphs, uses transpose to count incoming paths
    ///
    /// OPTIMIZED: Pre-computes transpose graph to avoid O(n²) iteration
    ///
    /// `beta` maps every node to its baseline (exogenous) score; nodes missing from it get 0.
    /// With `normalized`, the scores are rescaled to sum to 1 (which cancels a constant beta);
    /// otherwise the raw fixed point is returned. Also reports whether the iteration converged
    /// within `max_iter` rounds (it can't when alpha >= 1 / lambda_max).
    #[inline]
    fn get_katz_centrality(
        &self,
        alpha: f64,
        beta: FxHashMap<u64, f64>,
        max_iter: usize,
        tol: f64,
        normalized: bool,
    ) -> (FxHashMap<u64, f64>, bool) {
        let n = self.num_nodes();
        if n == 0 {
            return (FxHashMap::default(), true);
        }

        // Pre-compute transpose adjacency list (incoming edges)
        // This is the key optimization: O(m) instead of O(n²)
        let mut transpose: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        transpose.reserve(n);
        for &node in self.nodes.keys() {
            transpose.insert(node, Vec::with_capacity(8)); // Preallocate typical size
        }

        for (&from_node, neighbors) in &self.adjacency_list {
            for &to_node in neighbors {
                if let Some(incoming) = transpose.get_mut(&to_node) {
                    incoming.push(from_node);
                }
            }
        }

        // Use dense arrays for better cache locality (like PageRank optimization)
        let node_ids: Vec<u64> = self.nodes.keys().copied().collect();
        let mut node_to_idx: FxHashMap<u64, usize> = FxHashMap::default();
        node_to_idx.reserve(n);
        for (idx, &id) in node_ids.iter().enumerate() {
            node_to_idx.insert(id, idx);
        }

        // Per-node baseline, aligned with node_ids
        let beta: Vec<f64> = node_ids
            .iter()
            .map(|id| beta.get(id).copied().unwrap_or(0.0))
            .collect();

        // Initialize centrality arrays
        let mut centrality = beta.clone();
        let mut new_centrality = beta.clone();
        let mut converged = false;

        for _ in 0..max_iter {
            // Compute new centrality for each node
            for (idx, &node) in node_ids.iter().enumerate() {
                // Sum centrality from incoming neighbors
                let incoming_sum: f64 = transpose
                    .get(&node)
                    .map(|predecessors| {
                        predecessors
                            .iter()
                            .filter_map(|&pred| node_to_idx.get(&pred))
                            .map(|&pred_idx| centrality[pred_idx])
                            .sum()
                    })
                    .unwrap_or(0.0);

                // x_new = alpha * (incoming sum) + beta
                new_centrality[idx] = alpha * incoming_sum + beta[idx];
            }

            // Check convergence using vectorized L1 norm
            let max_change: f64 = new_centrality
                .iter()
                .zip(centrality.iter())
                .map(|(new, old)| (new - old).abs())
                .fold(0.0, f64::max);

            // Swap arrays (zero-cost with move semantics)
            std::mem::swap(&mut centrality, &mut new_centrality);

            if max_change < tol {
                converged = true;
                break;
            }
            if centrality.iter().any(|v| !v.is_finite()) {
                break; // Diverged (alpha too large); no point iterating further
            }
        }

        // Normalize by the sum using multiplication (faster than division)
        if normalized {
            let total: f64 = centrality.iter().sum();
            if total.is_finite() && total != 0.0 {
                let inv_total = 1.0 / total;
                for val in centrality.iter_mut() {
                    *val *= inv_total;
                }
            }
        }

        // Convert back to HashMap with node IDs
        let scores = node_ids
            .iter()
            .enumerate()
            .map(|(idx, &node_id)| (node_id, centrality[idx]))
            .collect();
        (scores, converged)
    }

    /// Get alpha centrality
    /// Generalization of eigenvector centrality with attenuation factor
    /// x = alpha * A * x + e
    /// where alpha is attenuation, A is adjacency matrix, e is exogenous factor
    ///
    /// Also reports whether the iteration converged within `max_iter` rounds (it can't when
    /// alpha >= 1 / lambda_max).
    #[inline]
    fn get_alpha_centrality(
        &self,
        alpha: f64,
        max_iter: usize,
        tol: f64,
    ) -> (FxHashMap<u64, f64>, bool) {
        let n = self.num_nodes();
        if n == 0 {
            return (FxHashMap::default(), true);
        }

        // Initialize centrality to 1.0 for all nodes
        let mut centrality: FxHashMap<u64, f64> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for &id in self.nodes.keys() {
            centrality.insert(id, 1.0);
        }
        let mut prev_centrality: FxHashMap<u64, f64> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut converged = false;

        for _ in 0..max_iter {
            // Swap instead of clone
            std::mem::swap(&mut centrality, &mut prev_centrality);
            let mut max_change: f64 = 0.0;

            for &node in self.nodes.keys() {
                // Sum of centralities of neighbors
                let neighbor_sum: f64 = self
                    .adjacency_list
                    .get(&node)
                    .map(|neighbors| {
                        neighbors
                            .iter()
                            .filter_map(|&neighbor| prev_centrality.get(&neighbor))
                            .sum()
                    })
                    .unwrap_or(0.0);

                // x = alpha * A x + e, with e = 1 for every node. Iterate the equation
                // itself: renormalizing inside the loop and then adding e (as this used
                // to) converges to something else, with nearly uniform scores.
                let new_value = alpha * neighbor_sum + 1.0;
                let prev_value = *prev_centrality.get(&node).unwrap();
                centrality.insert(node, new_value);

                let change = (new_value - prev_value).abs() / new_value.abs().max(1.0);
                max_change = max_change.max(change);
            }

            if max_change < tol {
                converged = true;
                break;
            }
            if centrality.values().any(|v| !v.is_finite()) {
                break;
            }
        }

        // Report the fixed point scaled to sum to 1.
        let total: f64 = centrality.values().sum();
        if total.is_finite() && total > 0.0 {
            let inv_total = 1.0 / total;
            for val in centrality.values_mut() {
                *val *= inv_total;
            }
        }

        (centrality, converged)
    }

    /// Get leverage centrality for each node
    /// Measures the degree connectivity of a node relative to its neighbors
    /// leverage(v) = (1/k_v) * sum((k_v - k_n) / (k_v + k_n))
    /// where k_v is degree of v, k_n is degree of neighbor n
    #[inline]
    fn get_leverage_centrality(&self) -> FxHashMap<u64, f64> {
        let n = self.num_nodes();
        let mut leverage = FxHashMap::with_capacity_and_hasher(n, Default::default());

        for &node in self.nodes.keys() {
            let k_v = self.degree(node) as f64;

            if k_v == 0.0 {
                leverage.insert(node, 0.0);
                continue;
            }

            let mut sum = 0.0;
            if let Some(neighbors) = self.adjacency_list.get(&node) {
                for &neighbor in neighbors {
                    let k_n = self.degree(neighbor) as f64;
                    let k_sum = k_v + k_n;
                    if k_sum > 0.0 {
                        let inv_k_sum = 1.0 / k_sum;
                        sum += (k_v - k_n) * inv_k_sum;
                    }
                }
            }

            let inv_k_v = 1.0 / k_v;
            let lev = sum * inv_k_v;
            leverage.insert(node, lev);
        }

        leverage
    }

    /// Get Dice similarity coefficient between all node pairs
    /// Dice coefficient: 2 * |A ∩ B| / (|A| + |B|)
    /// Measures neighborhood overlap, range [0, 1]
    /// Returns nested HashMap: node1 -> node2 -> similarity
    #[inline]
    fn get_dice_similarity(&self) -> FxHashMap<u64, FxHashMap<u64, f64>> {
        let n = self.num_nodes();
        let mut similarities = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut nodes = Vec::with_capacity(n);
        nodes.extend(self.nodes.keys().copied());

        for &node1 in &nodes {
            let mut node1_sims = FxHashMap::with_capacity_and_hasher(n, Default::default());
            let neighbors1: FxHashSet<&u64> = self
                .adjacency_list
                .get(&node1)
                .map(|v| v.iter().collect())
                .unwrap_or_default();

            for &node2 in &nodes {
                if node1 == node2 {
                    node1_sims.insert(node2, 1.0);
                    continue;
                }

                let neighbors2: FxHashSet<&u64> = self
                    .adjacency_list
                    .get(&node2)
                    .map(|v| v.iter().collect())
                    .unwrap_or_default();

                let intersection = neighbors1.intersection(&neighbors2).count();
                let size1 = neighbors1.len();
                let size2 = neighbors2.len();
                let size_sum = size1 + size2;

                let dice = if size_sum > 0 {
                    (2.0 * intersection as f64) * (1.0 / size_sum as f64)
                } else {
                    0.0
                };

                node1_sims.insert(node2, dice);
            }

            similarities.insert(node1, node1_sims);
        }

        similarities
    }

    /// Get Jaccard similarity index between all node pairs
    /// Jaccard index: |A ∩ B| / |A ∪ B|
    /// Classic set similarity measure, range [0, 1]
    /// Returns nested HashMap: node1 -> node2 -> similarity
    #[inline]
    fn get_jaccard_similarity(&self) -> FxHashMap<u64, FxHashMap<u64, f64>> {
        let n = self.num_nodes();
        let mut similarities = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut nodes = Vec::with_capacity(n);
        nodes.extend(self.nodes.keys().copied());

        for &node1 in &nodes {
            let mut node1_sims = FxHashMap::with_capacity_and_hasher(n, Default::default());
            let neighbors1: FxHashSet<&u64> = self
                .adjacency_list
                .get(&node1)
                .map(|v| v.iter().collect())
                .unwrap_or_default();

            for &node2 in &nodes {
                if node1 == node2 {
                    node1_sims.insert(node2, 1.0);
                    continue;
                }

                let neighbors2: FxHashSet<&u64> = self
                    .adjacency_list
                    .get(&node2)
                    .map(|v| v.iter().collect())
                    .unwrap_or_default();

                let intersection = neighbors1.intersection(&neighbors2).count();
                let union = neighbors1.union(&neighbors2).count();

                let jaccard = if union > 0 {
                    (intersection as f64) * (1.0 / union as f64)
                } else {
                    0.0
                };

                node1_sims.insert(node2, jaccard);
            }

            similarities.insert(node1, node1_sims);
        }

        similarities
    }

    /// Get Cosine similarity between all node pairs
    /// Cosine similarity: A·B / (||A|| ||B||)
    /// Normalized dot product of adjacency vectors, range [0, 1]
    /// Returns nested HashMap: node1 -> node2 -> similarity
    #[inline]
    fn get_cosine_similarity(&self) -> FxHashMap<u64, FxHashMap<u64, f64>> {
        let n = self.num_nodes();
        let mut similarities = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut nodes = Vec::with_capacity(n);
        nodes.extend(self.nodes.keys().copied());

        for &node1 in &nodes {
            let mut node1_sims = FxHashMap::with_capacity_and_hasher(n, Default::default());
            let neighbors1: FxHashSet<&u64> = self
                .adjacency_list
                .get(&node1)
                .map(|v| v.iter().collect())
                .unwrap_or_default();

            for &node2 in &nodes {
                if node1 == node2 {
                    node1_sims.insert(node2, 1.0);
                    continue;
                }

                let neighbors2: FxHashSet<&u64> = self
                    .adjacency_list
                    .get(&node2)
                    .map(|v| v.iter().collect())
                    .unwrap_or_default();

                let intersection = neighbors1.intersection(&neighbors2).count();
                let size1 = neighbors1.len();
                let size2 = neighbors2.len();

                let cosine = if size1 > 0 && size2 > 0 {
                    // One square root of the product, so identical neighborhoods give exactly
                    // 1.0 (the product of two roots can round to just below it)
                    let result = (intersection as f64) / ((size1 * size2) as f64).sqrt();
                    // Clamp to [0, 1] to handle floating-point precision issues
                    result.clamp(0.0, 1.0)
                } else {
                    0.0
                };

                node1_sims.insert(node2, cosine);
            }

            similarities.insert(node1, node1_sims);
        }

        similarities
    }

    /// Get Overlap coefficient between all node pairs
    /// Overlap coefficient: |A ∩ B| / min(|A|, |B|)
    /// Subset-based similarity measure, range [0, 1]
    /// Returns nested HashMap: node1 -> node2 -> similarity
    #[inline]
    fn get_overlap_similarity(&self) -> FxHashMap<u64, FxHashMap<u64, f64>> {
        let n = self.num_nodes();
        let mut similarities = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut nodes = Vec::with_capacity(n);
        nodes.extend(self.nodes.keys().copied());

        for &node1 in &nodes {
            let mut node1_sims = FxHashMap::with_capacity_and_hasher(n, Default::default());
            let neighbors1: FxHashSet<&u64> = self
                .adjacency_list
                .get(&node1)
                .map(|v| v.iter().collect())
                .unwrap_or_default();

            for &node2 in &nodes {
                if node1 == node2 {
                    node1_sims.insert(node2, 1.0);
                    continue;
                }

                let neighbors2: FxHashSet<&u64> = self
                    .adjacency_list
                    .get(&node2)
                    .map(|v| v.iter().collect())
                    .unwrap_or_default();

                let intersection = neighbors1.intersection(&neighbors2).count();
                let size1 = neighbors1.len();
                let size2 = neighbors2.len();
                let min_size = size1.min(size2);

                let overlap = if min_size > 0 {
                    (intersection as f64) * (1.0 / min_size as f64)
                } else {
                    0.0
                };

                node1_sims.insert(node2, overlap);
            }

            similarities.insert(node1, node1_sims);
        }

        similarities
    }

    // ========================================
    // TRAVERSAL OPERATIONS
    // ========================================

    /// Traverse from selected nodes to outward neighbors.
    /// Replaces the current node selection with neighbors in the outward direction.
    /// For directed graphs, this follows edges where selected nodes are sources.
    #[inline]
    pub fn trav_out(&mut self) -> PyResult<()> {
        // Get current selected nodes
        let n = self.selected_nodes.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_nodes.iter().copied());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Collect all neighbors
        let mut new_selection = FxHashSet::with_capacity_and_hasher(n, Default::default());

        if !self.directed {
            // For undirected graphs, get all neighbors
            for node_id in current_selection {
                if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                    new_selection.extend(neighbors.iter().copied());
                }
            }
        } else {
            // For directed graphs, only get outward neighbors (successors), in edge order
            for node_id in current_selection {
                for &(_, target) in self.out_pairs(node_id) {
                    new_selection.insert(target);
                }
            }
        }

        // Replace selection with neighbors
        self.selected_nodes = new_selection;
        Ok(())
    }

    /// Traverse from selected nodes to inward neighbors.
    /// Replaces the current node selection with neighbors in the inward direction.
    /// For directed graphs, this follows edges where selected nodes are targets.
    #[inline]
    pub fn trav_in(&mut self) -> PyResult<()> {
        // Get current selected nodes
        let n = self.selected_nodes.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_nodes.iter().copied());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Collect all neighbors
        let mut new_selection = FxHashSet::with_capacity_and_hasher(n, Default::default());

        if !self.directed {
            // For undirected graphs, get all neighbors
            for node_id in current_selection {
                if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                    new_selection.extend(neighbors.iter().copied());
                }
            }
        } else {
            // For directed graphs, only get inward neighbors (predecessors), in edge order
            for node_id in current_selection {
                for &(_, source) in self.in_pairs(node_id) {
                    new_selection.insert(source);
                }
            }
        }

        // Replace selection with neighbors
        self.selected_nodes = new_selection;
        Ok(())
    }

    /// Traverse from selected nodes to all neighbors (both directions).
    /// Replaces the current node selection with all connected neighbors.
    /// Works the same for directed and undirected graphs.
    #[inline]
    pub fn trav_both(&mut self) -> PyResult<()> {
        // Get current selected nodes
        let n = self.selected_nodes.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_nodes.iter().copied());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Collect all neighbors (both directions)
        let mut new_selection = FxHashSet::with_capacity_and_hasher(n, Default::default());
        for node_id in current_selection {
            // For all graphs, get neighbors from adjacency list (handles undirected)
            if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                new_selection.extend(neighbors.iter().copied());
            }

            // For directed graphs, also get predecessors, in edge order
            if self.directed {
                for &(_, source) in self.in_pairs(node_id) {
                    new_selection.insert(source);
                }
            }
        }

        // Replace selection with neighbors
        self.selected_nodes = new_selection;
        Ok(())
    }

    /// Traverse from selected nodes to outward edges.
    /// Replaces the current node selection with an edge selection of outbound edges.
    #[inline]
    pub fn trav_out_edge(&mut self) -> PyResult<()> {
        // Get current selected nodes
        let n = self.selected_nodes.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_nodes.iter().copied());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Clear node selection and build edge selection
        self.selected_nodes.clear();
        let mut new_edge_selection = FxHashSet::with_capacity_and_hasher(n, Default::default());

        for node_id in current_selection {
            // Edges with this node as source; undirected edges count either way
            new_edge_selection.extend(self.incident_edge_ids(node_id, true, !self.directed));
        }

        // Replace selection with edges
        self.selected_edges = new_edge_selection;
        Ok(())
    }

    /// Traverse from selected nodes to inward edges.
    /// Replaces the current node selection with an edge selection of inbound edges.
    #[inline]
    pub fn trav_in_edge(&mut self) -> PyResult<()> {
        // Get current selected nodes
        let n = self.selected_nodes.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_nodes.iter().copied());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Clear node selection and build edge selection
        self.selected_nodes.clear();
        let mut new_edge_selection = FxHashSet::with_capacity_and_hasher(n, Default::default());

        for node_id in current_selection {
            // Edges with this node as target; undirected edges count either way
            new_edge_selection.extend(self.incident_edge_ids(node_id, !self.directed, true));
        }

        // Replace selection with edges
        self.selected_edges = new_edge_selection;
        Ok(())
    }

    /// Traverse from selected edges to the nodes they point to.
    /// Replaces the current edge selection with a node selection of the edges' targets.
    #[inline]
    pub fn trav_out_node(&mut self) -> PyResult<()> {
        self.select_edge_ends(true);
        Ok(())
    }

    /// Traverse from selected edges to the nodes they leave.
    /// Replaces the current edge selection with a node selection of the edges' sources.
    #[inline]
    pub fn trav_in_node(&mut self) -> PyResult<()> {
        self.select_edge_ends(false);
        Ok(())
    }

    /// Traverse from selected edges to reverse edges.
    /// For each selected edge A→B, finds the reverse edge B→A (if it exists).
    /// If add_to_selection is true, adds reverse edges to selection; otherwise replaces.
    #[inline]
    pub fn trav_reverse_edge(&mut self, add_to_selection: bool) -> PyResult<()> {
        // Get current selected edges
        let n = self.selected_edges.len();
        let mut current_selection = Vec::with_capacity(n);
        current_selection.extend(self.selected_edges.iter().cloned());

        if current_selection.is_empty() {
            return Ok(()); // No selection, nothing to do
        }

        // Find reverse edges
        let mut reverse_edges = FxHashSet::with_capacity_and_hasher(n, Default::default());

        let index = self.edge_index();
        for edge_id in current_selection {
            // The reverse of A→B is every edge stored as B→A
            if let Some(&position) = index.position_by_id.get(&edge_id) {
                let edge = &self.edges[position];
                if let Some(positions) = index.positions_by_pair.get(&(edge.target, edge.source)) {
                    reverse_edges.extend(positions.iter().map(|&p| self.edges[p].id));
                }
            }
        }

        // Update selection based on add_to_selection parameter
        if add_to_selection {
            // Add reverse edges to current selection
            self.selected_edges.extend(reverse_edges);
        } else {
            // Replace selection with reverse edges
            self.selected_edges = reverse_edges;
        }

        Ok(())
    }

    pub fn count_weakly_connected_components(&self) -> usize {
        crate::algorithms::connectivity::count_weakly_connected_components(self)
    }

    /// Count strongly connected components.
    /// For directed graphs: maximal sets where every node is reachable from every other.
    /// For undirected graphs: equivalent to connected components (same as weakly connected).
    pub fn count_strongly_connected_components(&self) -> PyResult<usize> {
        crate::algorithms::connectivity::count_strongly_connected_components(self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Get all weakly connected components as sets of node IDs.
    /// For undirected graphs, this is the same as regular connected components.
    /// For directed graphs, ignores edge direction (treats as undirected).
    pub fn weakly_connected_components(&self) -> Vec<Vec<u64>> {
        crate::algorithms::connectivity::weakly_connected_components(self)
    }

    /// Get all strongly connected components as sets of node IDs.
    /// For directed graphs: maximal sets where every node is reachable from every other.
    /// For undirected graphs: equivalent to connected components (same as weakly connected).
    pub fn strongly_connected_components(&self) -> PyResult<Vec<Vec<u64>>> {
        crate::algorithms::connectivity::strongly_connected_components(self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Check if a directed graph is strongly connected.
    /// A directed graph is strongly connected if there is a path from every vertex
    /// to every other vertex following directed edges.
    pub fn is_strongly_connected(&self) -> PyResult<bool> {
        crate::algorithms::connectivity::is_strongly_connected(self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Check if a directed graph is weakly connected.
    /// A directed graph is weakly connected if the underlying undirected graph
    /// (ignoring edge directions) is connected.
    pub fn is_weakly_connected(&self) -> bool {
        crate::algorithms::connectivity::is_weakly_connected(self)
    }

    // ========== Trail Enumeration ==========

    /// Count all trails (walks with distinct edges) from source to target
    ///
    /// A trail is a walk where all edges are distinct, but nodes may repeat.
    /// This is different from:
    /// - Path: no repeated nodes or edges
    /// - Walk: nodes and edges may repeat freely
    ///
    /// Uses iterative DFS with edge tracking to avoid recursion limits.
    ///
    /// # Arguments
    /// * source - Starting node ID
    /// * target - Ending node ID
    /// * max_trails - Optional limit on number of trails to count (prevents explosion)
    ///
    /// # Returns
    /// * Number of distinct trails from source to target
    /// * Returns None if max_trails exceeded
    ///
    /// # Complexity
    /// * Can grow exponentially with graph size
    /// * Time: O(trails × avg_trail_length)
    /// * Space: O(edges) per trail in stack
    ///
    /// # Note
    /// * For undirected graphs, edges are considered bidirectional
    /// * Self-loops are traversed at most once per trail
    #[pyo3(signature = (source, target, max_trails=None))]
    fn count_trails(
        &self,
        source: u64,
        target: u64,
        max_trails: Option<usize>,
    ) -> PyResult<Option<usize>> {
        // Validate nodes exist
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} not found",
                source
            )));
        }
        if !self.nodes.contains_key(&target) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} not found",
                target
            )));
        }

        // If source == target, there's 1 trivial trail (empty path)
        if source == target {
            return Ok(Some(1));
        }

        let mut trail_count = 0usize;
        let limit = max_trails.unwrap_or(usize::MAX);

        // Stack stores: (current_node, IDs of the edges crossed so far). Edges are tracked by
        // ID, so each of several parallel edges can be crossed once (tracking node pairs let
        // only one of them be used per trail)
        let mut stack: Vec<(u64, FxHashSet<u64>)> = Vec::new();
        stack.push((source, FxHashSet::default()));

        while let Some((current, visited_edges)) = stack.pop() {
            // Undirected edges can be crossed from either end
            for (edge_id, neighbor) in self.incident_pairs(current, true, !self.directed) {
                if visited_edges.contains(&edge_id) {
                    continue;
                }
                // If we reached target, count this trail
                if neighbor == target {
                    trail_count += 1;
                    if trail_count >= limit {
                        return Ok(None); // Exceeded limit
                    }
                } else {
                    // Continue exploration
                    let mut new_visited = visited_edges.clone();
                    new_visited.insert(edge_id);
                    stack.push((neighbor, new_visited));
                }
            }
        }

        Ok(Some(trail_count))
    }

    /// Enumerate all trails (walks with distinct edges) from source to target
    ///
    /// Returns a list of trails, where each trail is a sequence of node IDs.
    ///
    /// # Arguments
    /// * source - Starting node ID
    /// * target - Ending node ID
    /// * max_trails - Optional limit on number of trails to return
    ///
    /// # Returns
    /// * Vec of trails, where each trail is Vec<u64> of node IDs
    /// * If max_trails exceeded, returns partial list
    ///
    /// # Warning
    /// * Can generate massive output for dense graphs
    /// * Use max_trails to limit memory usage
    #[pyo3(signature = (source, target, max_trails=None))]
    fn enumerate_trails(
        &self,
        source: u64,
        target: u64,
        max_trails: Option<usize>,
    ) -> PyResult<Vec<Vec<u64>>> {
        // Validate nodes exist
        if !self.nodes.contains_key(&source) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Source node {} not found",
                source
            )));
        }
        if !self.nodes.contains_key(&target) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Target node {} not found",
                target
            )));
        }

        let mut trails: Vec<Vec<u64>> = Vec::new();
        let limit = max_trails.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(trails);
        }

        // If source == target, return single empty trail
        if source == target {
            return Ok(vec![vec![source]]);
        }

        // Stack stores: (current_node, path, IDs of the edges crossed so far), tracked by ID as
        // in `count_trails()`
        type TrailFrame = (u64, Vec<u64>, FxHashSet<u64>);
        let mut stack: Vec<TrailFrame> = Vec::new();
        stack.push((source, vec![source], FxHashSet::default()));

        while let Some((current, path, visited_edges)) = stack.pop() {
            for (edge_id, neighbor) in self.incident_pairs(current, true, !self.directed) {
                if visited_edges.contains(&edge_id) {
                    continue;
                }
                let mut new_path = path.clone();
                new_path.push(neighbor);

                // If we reached target, save this trail
                if neighbor == target {
                    trails.push(new_path);
                    if trails.len() >= limit {
                        return Ok(trails); // Reached limit
                    }
                } else {
                    // Continue exploration
                    let mut new_visited = visited_edges.clone();
                    new_visited.insert(edge_id);
                    stack.push((neighbor, new_path, new_visited));
                }
            }
        }

        Ok(trails)
    }

    // ========== Reciprocity (Mutual Edges) ==========

    /// Find pairs of mutual (reciprocal) edges in directed graph
    ///
    /// Returns edge IDs of edges that have a reciprocal counterpart.
    /// For an edge A→B to be mutual, there must exist an edge B→A.
    ///
    /// # Returns
    /// * Vec<(u64, u64)> - Vector of (edge_id1, edge_id2) pairs where each pair
    ///   represents mutual edges. edge_id1 < edge_id2 for consistency.
    ///
    /// # Errors
    /// * Returns error if graph is undirected (only meaningful for directed graphs)
    ///
    /// # Examples
    /// ```ignore
    /// let mut g = Graph::new(true, false);
    /// g.add_edge("A", "B");  // edge_id 1
    /// g.add_edge("B", "A");  // edge_id 2 - mutual with 1
    /// g.add_edge("A", "C");  // edge_id 3 - no reciprocal
    ///
    /// let mutual = g.which_mutual();
    /// // Returns [(1, 2)]
    /// ```
    #[inline]
    pub fn which_mutual(&self) -> PyResult<Vec<(u64, u64)>> {
        if !self.directed {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "which_mutual() requires a directed graph",
            ));
        }

        let m = self.num_edges();
        let estimated_pairs = m / 10; // Estimate 10% mutual
        let mut mutual_pairs = Vec::with_capacity(estimated_pairs);
        let mut seen_pairs =
            FxHashSet::with_capacity_and_hasher(estimated_pairs, Default::default());

        // Edge IDs by (source, target), in edge order, so each lookup below is a single probe
        // rather than a scan of every edge
        let mut by_pair: FxHashMap<(u64, u64), Vec<u64>> =
            FxHashMap::with_capacity_and_hasher(m, Default::default());
        for e in &self.edges {
            by_pair.entry((e.source, e.target)).or_default().push(e.id);
        }
        let ids_from = |s: u64, t: u64| by_pair.get(&(s, t)).map_or(&[][..], Vec::as_slice);

        // For each edge, check if reverse edge exists
        for edge in &self.edges {
            let source = edge.source;
            let target = edge.target;

            // Skip self-loops
            if source == target {
                continue;
            }

            // Create canonical pair representation (smaller node first)
            let canonical = if source < target {
                (source, target)
            } else {
                (target, source)
            };

            // Skip if we've already processed this pair (a pair with no reverse edge gives
            // nothing however often it's seen)
            if !seen_pairs.insert(canonical) {
                continue;
            }

            // All edges from source to target, and from target to source (reverse)
            let forward_edges = ids_from(source, target);
            let reverse_edges = ids_from(target, source);

            // If both directions exist, they are mutual
            if !forward_edges.is_empty() && !reverse_edges.is_empty() {
                // Create pairs of mutual edges
                for &fwd_id in forward_edges {
                    for &rev_id in reverse_edges {
                        let pair = if fwd_id < rev_id {
                            (fwd_id, rev_id)
                        } else {
                            (rev_id, fwd_id)
                        };
                        mutual_pairs.push(pair);
                    }
                }
            }
        }

        Ok(mutual_pairs)
    }

    /// Calculate reciprocity (fraction of edges with reciprocal counterpart)
    ///
    /// Reciprocity measures the proportion of edges in a directed graph that are
    /// bidirectional (mutual). Returns a value between 0.0 and 1.0.
    ///
    /// The calculation depends on the mode:
    /// - "default": (# edges whose reverse edge exists) / (total # edges)
    /// - "ratio": (# mutual node pairs) / (# connected node pairs), as in igraph
    ///
    /// # Arguments
    /// * `mode` - Calculation mode: "default" or "ratio"
    ///
    /// # Returns
    /// * f64 - Reciprocity value between 0.0 (no mutual edges) and 1.0 (all mutual)
    ///
    /// # Errors
    /// * Returns error if graph is undirected
    /// * Returns error if mode is invalid
    ///
    /// # Examples
    /// ```ignore
    /// let mut g = Graph::new(true, false);
    /// g.add_edge("A", "B");
    /// g.add_edge("B", "A");  // Mutual with above
    /// g.add_edge("A", "C");  // No reciprocal
    ///
    /// let recip = g.reciprocity("default");
    /// // 2 mutual edges out of 3 total = 0.666...
    /// let ratio = g.reciprocity("ratio");
    /// // 1 mutual pair out of 2 connected pairs = 0.5
    /// ```
    #[pyo3(signature = (mode="default"))]
    #[inline]
    pub fn reciprocity(&self, mode: &str) -> PyResult<f64> {
        if !self.directed {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "reciprocity() requires a directed graph",
            ));
        }

        let num_edges = self.num_edges();
        if num_edges == 0 {
            return Ok(0.0);
        }

        if mode != "default" && mode != "ratio" {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid mode '{}'. Use 'default' or 'ratio'",
                mode
            )));
        }

        // Nodes by position, and the sources of the edges into each (self-loops left out)
        let ids: Vec<u64> = self.nodes.keys().copied().collect();
        let n = ids.len();
        let positions = crate::algorithms::csr::Positions::of(&ids);
        let pos = |id: u64| positions.get(id) as usize;
        let mut start = vec![0usize; n + 1];
        for e in self.edges.iter().filter(|e| e.source != e.target) {
            start[pos(e.target) + 1] += 1;
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start[..n].to_vec();
        let mut sources = vec![0u32; start[n]];
        for e in self.edges.iter().filter(|e| e.source != e.target) {
            let t = pos(e.target);
            sources[fill[t]] = pos(e.source) as u32;
            fill[t] += 1;
        }

        // Distinct directed pairs, and those whose reverse is also an edge: for each node, mark
        // its successors, then count its distinct predecessors among them
        let mut successor = vec![u32::MAX; n];
        let mut counted = vec![u32::MAX; n];
        let (mut distinct_pairs, mut reciprocated) = (0usize, 0usize);
        for (u, id) in ids.iter().enumerate() {
            let me = u as u32;
            for &x in self
                .adjacency_list
                .get(id)
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                let x = pos(x);
                if x != u && successor[x] != me {
                    successor[x] = me;
                    distinct_pairs += 1;
                }
            }
            for &v in &sources[start[u]..start[u + 1]] {
                let v = v as usize;
                if successor[v] == me && counted[v] != me {
                    counted[v] = me;
                    reciprocated += 1;
                }
            }
        }
        // Unordered pairs of nodes joined in both directions
        let mutual_pairs = reciprocated / 2;

        match mode {
            "default" => {
                // Both edges of each mutual pair count as reciprocated
                let inv_num_edges = 1.0 / num_edges as f64;
                Ok((2 * mutual_pairs) as f64 * inv_num_edges)
            }
            _ => {
                // Each connected pair counts once, whether mutual or one-way
                let connected_pairs = distinct_pairs - mutual_pairs;
                if connected_pairs == 0 {
                    return Ok(0.0);
                }
                Ok(mutual_pairs as f64 / connected_pairs as f64)
            }
        }
    }

    /// Find indices of multiple edges (edges between the same node pairs)
    ///
    /// Returns a list of edge IDs that are duplicates - i.e., edges that share
    /// the same source and target nodes as another edge. For undirected graphs,
    /// edges (u,v) and (v,u) are considered the same pair.
    ///
    /// # Returns
    ///
    /// Vector of edge IDs representing multiple/duplicate edges
    ///
    /// # Examples
    ///
    /// ```python
    /// # Create graph with multiple edges between same nodes
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B", label="edge1")
    /// g.add_edge("A", "B", label="edge2")  # Duplicate
    /// g.add_edge("B", "C", label="edge3")
    /// g.add_edge("B", "C", label="edge4")  # Duplicate
    ///
    /// multiple = g.which_multiple()
    /// # Returns edge IDs of duplicates (e.g., [2, 4])
    /// ```
    #[inline]
    pub fn which_multiple(&self) -> PyResult<Vec<u64>> {
        let m = self.num_edges();
        let mut seen_pairs = FxHashMap::with_capacity_and_hasher(m, Default::default());
        let estimated_multiples = m / 10; // Estimate 10% are multiples
        let mut multiple_edges = Vec::with_capacity(estimated_multiples);

        // Iterate through all edges
        for edge in &self.edges {
            let source = edge.source;
            let target = edge.target;
            let edge_id = edge.id;

            // For undirected graphs, normalize the pair (smaller node ID first)
            let pair = if self.directed || source <= target {
                (source, target)
            } else {
                (target, source)
            };

            // Check if we've seen this pair before
            if let Some(&first_edge_id) = seen_pairs.get(&pair) {
                // This is a multiple edge - add to results if not already there
                if !multiple_edges.contains(&first_edge_id) {
                    multiple_edges.push(first_edge_id);
                }
                multiple_edges.push(edge_id);
            } else {
                // First time seeing this pair
                seen_pairs.insert(pair, edge_id);
            }
        }

        Ok(multiple_edges)
    }

    /// Count multiple edges grouped by node pair
    ///
    /// Returns a dictionary mapping node pairs to the count of edges between them.
    /// Only includes pairs with 2 or more edges. For undirected graphs, returns
    /// unordered pairs (smaller node ID first).
    ///
    /// # Returns
    ///
    /// Dictionary mapping (source_id, target_id) tuples to edge counts, sorted by pair
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B")
    /// g.add_edge("A", "B")  # Second edge
    /// g.add_edge("A", "B")  # Third edge
    /// g.add_edge("B", "C")  # Single edge
    ///
    /// counts = g.count_multiple()
    /// # Returns node IDs: {(node_id_a, node_id_b): 3}
    /// # Single edges like (node_id_b, node_id_c) are not included
    /// ```
    #[inline]
    pub fn count_multiple(&self) -> PyResult<std::collections::BTreeMap<(u64, u64), usize>> {
        let m = self.num_edges();
        let mut pair_counts = FxHashMap::with_capacity_and_hasher(m, Default::default());

        // Count edges between each node pair
        for edge in &self.edges {
            let source = edge.source;
            let target = edge.target;

            // For undirected graphs, normalize the pair
            let pair = if self.directed || source <= target {
                (source, target)
            } else {
                (target, source)
            };

            *pair_counts.entry(pair).or_insert(0) += 1;
        }

        // Filter for multiples only (count >= 2) and return node IDs, ordered by pair
        let result = pair_counts
            .into_iter()
            .filter(|&(_, count)| count >= 2)
            .collect();

        Ok(result)
    }

    /// Find indices of self-loop edges (edges from a node to itself)
    ///
    /// Returns a list of edge IDs for all edges where source equals target.
    ///
    /// # Returns
    ///
    /// Vector of edge IDs representing self-loops
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B")
    /// g.add_edge("A", "A")  # Self-loop
    /// g.add_edge("B", "C")
    /// g.add_edge("C", "C")  # Self-loop
    ///
    /// loops = g.which_loops()
    /// # Returns edge IDs of self-loops (e.g., [2, 4])
    /// ```
    #[inline]
    pub fn which_loops(&self) -> PyResult<Vec<u64>> {
        let m = self.num_edges();
        let estimated_loops = m / 20; // Estimate 5% are loops
        let mut loop_edges = Vec::with_capacity(estimated_loops);

        for edge in &self.edges {
            if edge.source == edge.target {
                loop_edges.push(edge.id);
            }
        }

        Ok(loop_edges)
    }

    /// Count self-loops grouped by node
    ///
    /// Returns a dictionary mapping node labels to the count of self-loops for that node.
    /// Only includes nodes with at least one self-loop.
    ///
    /// # Returns
    ///
    /// Dictionary mapping node IDs to self-loop counts, sorted by node ID
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B")
    /// g.add_edge("A", "A")  # Self-loop
    /// g.add_edge("A", "A")  # Another self-loop
    /// g.add_edge("B", "B")  # Self-loop
    ///
    /// loops = g.count_loops()
    /// # Returns: {a_id: 2, b_id: 1} where a_id, b_id are node IDs
    /// ```
    #[inline]
    pub fn count_loops(&self) -> PyResult<std::collections::BTreeMap<u64, usize>> {
        let mut loop_counts: std::collections::BTreeMap<u64, usize> =
            std::collections::BTreeMap::new();

        // Count self-loops per node
        for edge in &self.edges {
            if edge.source == edge.target {
                *loop_counts.entry(edge.source).or_insert(0) += 1;
            }
        }

        Ok(loop_counts)
    }

    /// Remove all self-loops from the graph
    ///
    /// A self-loop is an edge where source == target. This method removes all such edges.
    ///
    /// # Returns
    /// * Number of self-loops removed
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B")
    /// g.add_edge("A", "A")  # Self-loop
    /// g.add_edge("B", "B")  # Self-loop
    ///
    /// removed = g.remove_selfloops()
    /// # removed == 2
    /// ```
    pub fn remove_selfloops(&mut self) -> PyResult<usize> {
        let loop_ids: FxHashSet<u64> = self
            .edges
            .iter()
            .filter(|e| e.source == e.target)
            .map(|e| e.id)
            .collect();
        self.remove_edges_by_ids(&loop_ids);
        Ok(loop_ids.len())
    }

    /// Remove duplicate edges, keeping only one edge per node pair
    ///
    /// For each pair of nodes with multiple edges, keeps the first edge (lowest ID)
    /// and removes all others.
    ///
    /// # Arguments
    /// * `keep_distinct_attrs` - If true, edges with different attributes are kept
    ///
    /// # Returns
    /// * Number of duplicate edges removed
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B", weight=1.0)
    /// g.add_edge("A", "B", weight=2.0)  # Duplicate
    /// g.add_edge("A", "B", weight=3.0)  # Duplicate
    ///
    /// removed = g.remove_duplicate_edges(False)
    /// # removed == 2
    /// ```
    pub fn remove_duplicate_edges(&mut self, keep_distinct_attrs: bool) -> PyResult<usize> {
        use std::collections::BTreeMap;

        let m = self.num_edges();
        let mut edges_to_remove: Vec<u64> = Vec::with_capacity(m / 10);

        if keep_distinct_attrs {
            // Group by (node_pair, attribute_signature)
            // Use BTreeMap for deterministic ordering
            let mut seen: FxHashMap<(u64, u64), BTreeMap<String, u64>> = FxHashMap::default();

            for edge in &self.edges {
                let pair = if self.directed {
                    (edge.source, edge.target)
                } else {
                    (edge.source.min(edge.target), edge.source.max(edge.target))
                };

                // Create attribute signature
                let mut sig_parts: Vec<String> = Vec::new();

                // Include weight in signature
                if let Some(w) = edge.weight {
                    sig_parts.push(format!("w:{}", w));
                }

                // Include sorted attributes (need GIL to access PyDict)
                if let Some(ref attrs) = edge.attributes {
                    Python::with_gil(|py| {
                        let dict = attrs.bind(py);
                        let mut attr_pairs: Vec<(String, String)> = dict
                            .iter()
                            .map(|(k, v)| (k.to_string(), format!("{:?}", v)))
                            .collect();
                        attr_pairs.sort_by(|a, b| a.0.cmp(&b.0));
                        for (k, v) in attr_pairs {
                            sig_parts.push(format!("{}:{}", k, v));
                        }
                    });
                }

                let signature = sig_parts.join("|");

                let pair_map = seen.entry(pair).or_default();
                if let Some(&first_id) = pair_map.get(&signature) {
                    // Duplicate with same attributes - mark for removal
                    if edge.id != first_id {
                        edges_to_remove.push(edge.id);
                    }
                } else {
                    pair_map.insert(signature, edge.id);
                }
            }
        } else {
            // Simple mode: just look at node pairs
            let mut seen: FxHashMap<(u64, u64), u64> = FxHashMap::default();

            for edge in &self.edges {
                let pair = if self.directed {
                    (edge.source, edge.target)
                } else {
                    (edge.source.min(edge.target), edge.source.max(edge.target))
                };

                if let Some(&first_id) = seen.get(&pair) {
                    // Duplicate - mark for removal (keep first)
                    if edge.id != first_id {
                        edges_to_remove.push(edge.id);
                    }
                } else {
                    seen.insert(pair, edge.id);
                }
            }
        }

        let edges_to_remove: FxHashSet<u64> = edges_to_remove.into_iter().collect();
        self.remove_edges_by_ids(&edges_to_remove);
        Ok(edges_to_remove.len())
    }

    /// Simplify the graph by removing self-loops and duplicate edges
    ///
    /// Equivalent to calling remove_selfloops() followed by remove_duplicate_edges().
    ///
    /// # Returns
    /// * Tuple of (selfloops_removed, duplicates_removed)
    ///
    /// # Examples
    ///
    /// ```python
    /// g = Graph(directed=True)
    /// g.add_edge("A", "B")
    /// g.add_edge("A", "B")  # Duplicate
    /// g.add_edge("A", "A")  # Self-loop
    ///
    /// loops, dupes = g.simplify()
    /// # loops == 1, dupes == 1
    /// ```
    pub fn simplify(&mut self) -> PyResult<(usize, usize)> {
        let loops_removed = self.remove_selfloops()?;
        let dupes_removed = self.remove_duplicate_edges(false)?;
        Ok((loops_removed, dupes_removed))
    }

    // ========== Assortativity ==========

    /// Calculate degree assortativity coefficient
    ///
    /// Measures the tendency of nodes to connect to other nodes with similar degrees.
    /// Returns Pearson correlation coefficient of node degrees across edges.
    ///
    /// Computes node degrees and uses them as numeric attributes in the
    /// assortativity() function.
    ///
    /// # Returns
    /// * f64 - Assortativity coefficient in range [-1, 1]
    ///   - r > 0: assortative (high-degree nodes connect to high-degree nodes)
    ///   - r < 0: disassortative (high-degree nodes connect to low-degree nodes)
    ///   - r ≈ 0: no degree correlation
    ///
    /// # Errors
    /// * Returns error if graph has no edges or insufficient variance
    ///
    /// # Examples
    ///
    /// ```python
    /// # Assortative network (similar degrees connect)
    /// g = Graph(directed=False)
    /// g.add_edge("Hub1", "Hub2")  # High-degree hubs connect
    /// g.add_edge("Hub1", "Hub3")
    /// g.add_edge("Hub2", "Hub3")
    /// g.add_edge("Leaf1", "Leaf2")  # Low-degree leaves connect
    ///
    /// r = g.assortativity_degree()
    /// # Returns positive value (assortative)
    /// ```
    ///
    /// # References
    /// Newman, M.E.J. "Assortative mixing in networks" (2002)
    #[inline]
    pub fn assortativity_degree(&self) -> PyResult<f64> {
        let m = self.edges.len();
        if m == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot calculate assortativity for graph with no edges",
            ));
        }

        // The degree at each end of an edge: the total degree on an undirected graph, and on a
        // directed one the out-degree of the source and the in-degree of the target. The sums
        // over the edges are whole numbers, added exactly (in any order) from the neighbor lists:
        // a node's degree is how many edges it is the end of, and an undirected edge is listed
        // at both ends.
        let slots = NodeSlots::new(self);
        let mut out_degree = vec![0u64; slots.len];
        let mut in_degree = vec![0u64; if self.directed { slots.len } else { 0 }];
        for (&node, neighbors) in &self.adjacency_list {
            out_degree[slots.slot(node)] = neighbors.len() as u64;
            if self.directed {
                for &v in neighbors {
                    in_degree[slots.slot(v)] += 1;
                }
            }
        }
        let in_degree = if self.directed {
            &in_degree
        } else {
            &out_degree
        };
        let (mut num1, mut sum_x, mut sum_y, mut sum_x2, mut sum_y2) = (0u128, 0, 0, 0, 0);
        for (&node, neighbors) in &self.adjacency_list {
            let x = out_degree[slots.slot(node)] as u128;
            let ends: u128 = neighbors
                .iter()
                .map(|&v| in_degree[slots.slot(v)] as u128)
                .sum();
            num1 += x * ends;
            sum_x += x * x;
            sum_x2 += x * x * x;
        }
        for &y in in_degree {
            let y = y as u128;
            sum_y += y * y;
            sum_y2 += y * y * y;
        }
        if !self.directed {
            // Each edge was counted from both ends, as were its ends' degrees
            num1 /= 2;
            (sum_x, sum_y) = (sum_x / 2, sum_y / 2);
            (sum_x2, sum_y2) = (sum_x2 / 2, sum_y2 / 2);
        }
        let m_f64 = m as f64;
        let (num1, sum_x, sum_y, sum_x2, sum_y2) = (
            num1 as f64,
            sum_x as f64,
            sum_y as f64,
            sum_x2 as f64,
            sum_y2 as f64,
        );

        // Apply undirected/directed normalization (same as assortativity())
        let (numerator, denominator) = if !self.directed {
            // Undirected: special formula
            let num2 = (sum_x + sum_y) / (m_f64 * 2.0);
            let den1 = (sum_x2 + sum_y2) / (m_f64 * 2.0);
            let num1_normalized = num1 / m_f64;

            let num = num1_normalized - num2 * num2;
            let den = den1 - num2 * num2;
            (num, den)
        } else {
            // Directed: standard Pearson correlation
            let mean_x = sum_x / m_f64;
            let mean_y = sum_y / m_f64;

            let num = num1 / m_f64 - mean_x * mean_y;
            let var_x = sum_x2 / m_f64 - mean_x * mean_x;
            let var_y = sum_y2 / m_f64 - mean_y * mean_y;
            let den = (var_x * var_y).sqrt();

            (num, den)
        };

        // Handle zero variance case (all nodes have same degree) - return NaN
        if denominator.abs() < 1e-10 {
            return Ok(f64::NAN);
        }

        Ok(numerator / denominator)
    }

    // ========== Node Similarity ==========

    /// Calculate pairwise similarity between nodes based on their neighborhoods
    ///
    /// Computes structural similarity using various metrics that compare the neighborhoods
    /// (adjacent nodes) of node pairs. Higher values indicate more similar neighborhood
    /// structure, useful for link prediction and community detection.
    ///
    /// # Arguments
    /// * `nodes` - List of node labels to compute similarities for. If empty, computes for all nodes.
    /// * `method` - Similarity metric: "jaccard", "dice", "invlogweighted", "cosine"
    ///
    /// # Returns
    /// * Vec<Vec<f64>> - Similarity matrix where entry (i,j) is similarity between nodes[i] and nodes[j]
    ///
    /// # Similarity Metrics
    ///
    /// ## Jaccard Similarity
    /// ```text
    /// sim(u,v) = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
    /// ```
    /// - Range: [0, 1]
    /// - 1 = identical neighborhoods, 0 = no common neighbors
    ///
    /// ## Dice Similarity
    /// ```text
    /// sim(u,v) = 2|N(u) ∩ N(v)| / (|N(u)| + |N(v)|)
    /// ```
    /// - Range: [0, 1]
    /// - Gives more weight to common neighbors than Jaccard
    ///
    /// ## Inverse Log-Weighted Similarity
    /// ```text
    /// sim(u,v) = Σ_{w ∈ N(u) ∩ N(v)} 1 / log(|N(w)|)
    /// ```
    /// - Higher weight for rare neighbors (low degree)
    /// - Used in link prediction (Adamic-Adar index)
    ///
    /// ## Cosine Similarity
    /// ```text
    /// sim(u,v) = |N(u) ∩ N(v)| / sqrt(|N(u)| × |N(v)|)
    /// ```
    /// - Range: [0, 1]
    /// - Normalized dot product of adjacency vectors
    ///
    /// # Examples
    ///
    /// ```python
    /// # Link prediction: find similar nodes
    /// g = Graph(directed=False)
    /// g.add_edges([("A", "C"), ("A", "D"), ("B", "C"), ("B", "D")])
    ///
    /// sim = g.get_pairwise_similarity(["A", "B"], method="jaccard")
    /// # A and B have identical neighborhoods → high similarity
    /// ```
    ///
    /// # References
    /// - Liben-Nowell & Kleinberg (2007). "The link-prediction problem for social networks"
    /// - Adamic & Adar (2003). "Friends and neighbors on the Web"
    pub fn get_pairwise_similarity(
        &self,
        py: Python,
        nodes: Vec<PyObject>,
        method: &str,
    ) -> PyResult<Vec<Vec<f64>>> {
        // Resolve nodes (can be IDs or labels) to IDs
        let node_ids: Vec<u64> = if nodes.is_empty() {
            // Use all nodes
            self.nodes.keys().copied().collect()
        } else {
            nodes
                .iter()
                .map(|node| {
                    // Try as integer (node ID)
                    if let Ok(id) = node.extract::<u64>(py) {
                        if self.nodes.contains_key(&id) {
                            Ok(id)
                        } else {
                            Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "Node with ID {} not found",
                                id
                            )))
                        }
                    }
                    // Try as string (node label)
                    else if let Ok(label) = node.extract::<String>(py) {
                        self.node_labels.get(&label).copied().ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "Node with label '{}' not found",
                                label
                            ))
                        })
                    } else {
                        Err(pyo3::exceptions::PyValueError::new_err(
                            "Node must be an integer (ID) or string (label)",
                        ))
                    }
                })
                .collect::<PyResult<Vec<u64>>>()?
        };

        let n = node_ids.len();
        let mut sim_matrix = vec![vec![0.0; n]; n];

        // Build neighborhood sets for each node
        let mut neighborhoods: FxHashMap<u64, FxHashSet<u64>> = FxHashMap::default();

        for &node_id in &node_ids {
            let mut neighbors = FxHashSet::default();

            for edge in &self.edges {
                if edge.source == node_id {
                    neighbors.insert(edge.target);
                }
                if !self.directed && edge.target == node_id {
                    neighbors.insert(edge.source);
                }
            }

            neighborhoods.insert(node_id, neighbors);
        }

        // Compute pairwise similarities
        match method {
            "jaccard" => {
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            sim_matrix[i][j] = 1.0;
                        } else {
                            let n_i = &neighborhoods[&node_ids[i]];
                            let n_j = &neighborhoods[&node_ids[j]];

                            let intersection: usize = n_i.intersection(n_j).count();
                            let union: usize = n_i.union(n_j).count();

                            sim_matrix[i][j] = if union > 0 {
                                intersection as f64 / union as f64
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            "dice" => {
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            sim_matrix[i][j] = 1.0;
                        } else {
                            let n_i = &neighborhoods[&node_ids[i]];
                            let n_j = &neighborhoods[&node_ids[j]];

                            let intersection: usize = n_i.intersection(n_j).count();
                            let sum_sizes = n_i.len() + n_j.len();

                            sim_matrix[i][j] = if sum_sizes > 0 {
                                (2.0 * intersection as f64) / sum_sizes as f64
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            "invlogweighted" => {
                // Compute degree for all nodes (needed for weighting)
                let mut degrees: FxHashMap<u64, usize> = FxHashMap::default();
                for edge in &self.edges {
                    *degrees.entry(edge.source).or_insert(0) += 1;
                    if !self.directed {
                        *degrees.entry(edge.target).or_insert(0) += 1;
                    }
                }

                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            sim_matrix[i][j] = 1.0;
                        } else {
                            let n_i = &neighborhoods[&node_ids[i]];
                            let n_j = &neighborhoods[&node_ids[j]];

                            let mut weighted_sum = 0.0;
                            for common_neighbor in n_i.intersection(n_j) {
                                let degree = *degrees.get(common_neighbor).unwrap_or(&1);
                                if degree > 1 {
                                    weighted_sum += 1.0 / (degree as f64).ln();
                                }
                            }

                            sim_matrix[i][j] = weighted_sum;
                        }
                    }
                }
            }
            "cosine" => {
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            sim_matrix[i][j] = 1.0;
                        } else {
                            let n_i = &neighborhoods[&node_ids[i]];
                            let n_j = &neighborhoods[&node_ids[j]];

                            let intersection: usize = n_i.intersection(n_j).count();
                            let denominator = ((n_i.len() * n_j.len()) as f64).sqrt();

                            sim_matrix[i][j] = if denominator > 0.0 {
                                intersection as f64 / denominator
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown similarity method '{}'. Choose from: jaccard, dice, invlogweighted, cosine",
                    method
                )));
            }
        }

        Ok(sim_matrix)
    }

    /// Calculate assortativity coefficient for nominal (categorical) node attributes
    ///
    /// Measures the tendency of nodes with the same attribute value to connect.
    /// Uses Newman's formula for categorical attributes.
    ///
    /// Formula:
    /// r = (Σᵢ eᵢᵢ - Σᵢ aᵢbᵢ) / (1 - Σᵢ aᵢbᵢ)
    ///
    /// where:
    /// - eᵢⱼ = fraction of edges connecting attribute i to attribute j
    /// - aᵢ = fraction of edges with source node having attribute i
    /// - bᵢ = fraction of edges with target node having attribute i
    ///
    /// # Arguments
    /// * `attribute` - Name of the categorical node attribute to analyze
    ///
    /// # Returns
    /// * f64 - Assortativity coefficient in range [-1, 1]
    ///   - r > 0: assortative (same types connect)
    ///   - r < 0: disassortative (different types connect)
    ///   - r = 1: perfect assortativity (only same-type connections)
    ///
    /// # Errors
    /// * Returns error if attribute doesn't exist on nodes or graph has no edges
    ///
    /// # Examples
    ///
    /// ```python
    /// # Social network with user types
    /// g = Graph(directed=False)
    /// g.add_node("Alice", type="student")
    /// g.add_node("Bob", type="student")
    /// g.add_node("Prof1", type="professor")
    ///
    /// g.add_edge("Alice", "Bob")  # student-student
    /// g.add_edge("Alice", "Prof1")  # student-professor
    ///
    /// r = g.get_assortativity_nominal("type")
    /// # Positive if students mostly connect to students
    /// ```
    ///
    /// # References
    /// Newman, M.E.J. "Mixing patterns in networks" (2003)
    #[inline]
    pub fn get_assortativity_nominal(&self, attribute: &str) -> PyResult<f64> {
        let m = self.edges.len();
        if m == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot calculate assortativity for graph with no edges",
            ));
        }

        Python::with_gil(|py| {
            // Extract attribute values for all nodes
            let n = self.nodes.len();
            let mut node_attrs = FxHashMap::with_capacity_and_hasher(n, Default::default());

            for (node_id, node) in &self.nodes {
                if let Some(ref attrs) = node.attributes {
                    let dict = attrs.bind(py);
                    if let Ok(Some(value)) = dict.get_item(attribute) {
                        let attr_str = value.to_string();
                        node_attrs.insert(*node_id, attr_str);
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Attribute '{}' not found on node {}",
                            attribute, node_id
                        )));
                    }
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Node {} has no attributes",
                        node_id
                    )));
                }
            }

            // Build mixing matrix: count edges between attribute types
            let mut attribute_types = Vec::with_capacity(n);
            attribute_types.extend(node_attrs.values().cloned());
            attribute_types.sort();
            attribute_types.dedup();

            let n_types = attribute_types.len();
            if n_types < 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Need at least 2 different attribute values to calculate assortativity",
                ));
            }

            // Map attribute values to indices
            let mut attr_to_idx = FxHashMap::with_capacity_and_hasher(n_types, Default::default());
            for (idx, attr) in attribute_types.iter().enumerate() {
                attr_to_idx.insert(attr.clone(), idx);
            }

            // Count edges for mixing matrix
            let mut e_matrix = vec![vec![0usize; n_types]; n_types];

            for edge in &self.edges {
                let src_attr = node_attrs.get(&edge.source).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Missing attribute for node {}",
                        edge.source
                    ))
                })?;
                let tgt_attr = node_attrs.get(&edge.target).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Missing attribute for node {}",
                        edge.target
                    ))
                })?;

                let i = attr_to_idx[src_attr];
                let j = attr_to_idx[tgt_attr];

                // For undirected graphs, each edge contributes to both (i,j) and (j,i)
                // This makes the mixing matrix symmetric
                e_matrix[i][j] += 1;
                if !self.directed {
                    e_matrix[j][i] += 1;
                }
            }

            // Calculate assortativity using Newman's formula
            let m_f64 = m as f64;

            // Calculate eᵢⱼ (edge fractions)
            // For undirected: each edge counted twice in e_matrix, so divide by 2*m
            // For directed: edges counted once, so divide by m
            let inv_normalization = if self.directed {
                1.0 / m_f64
            } else {
                1.0 / (2.0 * m_f64)
            };
            let e_ij: Vec<Vec<f64>> = e_matrix
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&count| count as f64 * inv_normalization)
                        .collect()
                })
                .collect();

            // Calculate aᵢ and bᵢ (marginal sums)
            let a_i: Vec<f64> = (0..n_types)
                .map(|i| (0..n_types).map(|j| e_ij[i][j]).sum())
                .collect();

            let b_i: Vec<f64> = (0..n_types)
                .map(|j| (0..n_types).map(|i| e_ij[i][j]).sum())
                .collect();

            // Σᵢ eᵢᵢ (trace - same-type connections)
            let trace: f64 = (0..n_types).map(|i| e_ij[i][i]).sum();

            // Σᵢ aᵢbᵢ (expected same-type connections)
            let sum_ab: f64 = (0..n_types).map(|i| a_i[i] * b_i[i]).sum();

            let numerator = trace - sum_ab;
            let denominator = 1.0 - sum_ab;

            if denominator.abs() < 1e-10 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Insufficient mixing to calculate assortativity",
                ));
            }

            Ok(numerator / denominator)
        })
    }

    /// Calculate assortativity coefficient for numeric node attributes
    ///
    /// Measures the tendency of nodes with similar numeric attribute values to connect.
    /// Returns Pearson correlation coefficient of attribute values across edges.
    ///
    /// Formula:
    /// r = (Σᵢ xᵢyᵢ - Σᵢ xᵢ Σᵢ yᵢ / M) / √[(Σᵢ xᵢ² - (Σᵢ xᵢ)² / M)(Σᵢ yᵢ² - (Σᵢ yᵢ)² / M)]
    ///
    /// where:
    /// - xᵢ, yᵢ = attribute values of nodes at ends of edge i
    /// - M = number of edges
    ///
    /// # Arguments
    /// * `attribute` - Name of the numeric node attribute to analyze
    ///
    /// # Returns
    /// * f64 - Assortativity coefficient in range [-1, 1]
    ///   - r > 0: assortative (similar values connect)
    ///   - r < 0: disassortative (dissimilar values connect)
    ///   - r ≈ 0: no correlation
    ///
    /// # Errors
    /// * Returns error if attribute doesn't exist, isn't numeric, or has no variance
    ///
    /// # Examples
    ///
    /// ```python
    /// # Network with age-based connections
    /// g = Graph(directed=False)
    /// g.add_node("Alice", age=25)
    /// g.add_node("Bob", age=27)
    /// g.add_node("Carol", age=55)
    ///
    /// g.add_edge("Alice", "Bob")  # Similar ages
    /// g.add_edge("Carol", "Carol")  # Self-loop
    ///
    /// r = g.assortativity("age")
    /// # Positive if similar ages tend to connect
    /// ```
    ///
    /// # References
    /// Newman, M.E.J. "Assortative mixing in networks" (2002)
    #[inline]
    pub fn assortativity(&self, attribute: &str) -> PyResult<f64> {
        let m = self.edges.len();
        if m == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot calculate assortativity for graph with no edges",
            ));
        }

        Python::with_gil(|py| {
            // Extract numeric attribute values for all nodes
            let n = self.nodes.len();
            let mut node_attrs = FxHashMap::with_capacity_and_hasher(n, Default::default());

            for (node_id, node) in &self.nodes {
                if let Some(ref attrs) = node.attributes {
                    let dict = attrs.bind(py);
                    if let Ok(Some(value)) = dict.get_item(attribute) {
                        // Try to extract as float
                        let attr_val: f64 = value.extract().map_err(|_| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "Attribute '{}' on node {} is not numeric",
                                attribute, node_id
                            ))
                        })?;
                        node_attrs.insert(*node_id, attr_val);
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Attribute '{}' not found on node {}",
                            attribute, node_id
                        )));
                    }
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Node {} has no attributes",
                        node_id
                    )));
                }
            }

            // Extract attribute values for source and target of each edge
            let mut x_vals: Vec<f64> = Vec::with_capacity(m);
            let mut y_vals: Vec<f64> = Vec::with_capacity(m);

            for edge in &self.edges {
                let x = *node_attrs.get(&edge.source).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Missing attribute for node {}",
                        edge.source
                    ))
                })?;
                let y = *node_attrs.get(&edge.target).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Missing attribute for node {}",
                        edge.target
                    ))
                })?;

                x_vals.push(x);
                y_vals.push(y);
            }

            // Calculate Pearson correlation coefficient
            let m_f64 = m as f64;

            if !self.directed {
                // Undirected graph - special handling
                let inv_m = 1.0 / m_f64;
                let inv_2m = 1.0 / (m_f64 * 2.0);
                let mut num1 = 0.0;
                let mut num2 = 0.0;
                let mut den1 = 0.0;

                for (x, y) in x_vals.iter().zip(y_vals.iter()) {
                    num1 += x * y;
                    num2 += x + y;
                    den1 += x * x + y * y;
                }

                num1 *= inv_m;
                den1 *= inv_2m;
                num2 *= inv_2m;
                let num2_sq = num2 * num2;

                let numerator = num1 - num2_sq;
                let denominator = den1 - num2_sq;

                if denominator.abs() < 1e-10 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Insufficient variance in attribute values to calculate assortativity",
                    ));
                }

                Ok(numerator / denominator)
            } else {
                // Directed graph
                let inv_m = 1.0 / m_f64;
                let sum_x: f64 = x_vals.iter().sum();
                let sum_y: f64 = y_vals.iter().sum();
                let sum_xy: f64 = x_vals.iter().zip(y_vals.iter()).map(|(x, y)| x * y).sum();
                let sum_x2: f64 = x_vals.iter().map(|x| x * x).sum();
                let sum_y2: f64 = y_vals.iter().map(|y| y * y).sum();

                let numerator = sum_xy - (sum_x * sum_y) * inv_m;
                let denominator_x = sum_x2 - (sum_x * sum_x) * inv_m;
                let denominator_y = sum_y2 - (sum_y * sum_y) * inv_m;
                let denominator = (denominator_x * denominator_y).sqrt();

                if denominator.abs() < 1e-10 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Insufficient variance in attribute values to calculate assortativity",
                    ));
                }

                Ok(numerator / denominator)
            }
        })
    }

    // ========== Graph Spectrum ==========

    /// Compute the spectrum of the adjacency matrix
    ///
    /// Matrix rows/columns follow node creation order, returned as "nodes" so that
    /// `vectors[i][j]` is the entry of eigenvector `i` for node `nodes[j]`. Parallel edges
    /// sum their weights and an undirected self-loop contributes its weight once to the
    /// diagonal (the `networkx.to_scipy_sparse_array` convention).
    ///
    /// Undirected graphs use a symmetric eigensolver and return real eigenvalues with
    /// eigenvectors. A directed graph's adjacency matrix is not symmetric, so its
    /// eigenvalues come from a general (Francis QR) solver and are returned as complex numbers;
    /// "vectors" and "spectral_gap" are None in that case.
    ///
    /// # Arguments
    /// * `which` - Which eigenvalues to compute:
    ///   - "all": All eigenvalues (dense O(n³))
    ///   - "largest": Largest k eigenvalues (by real part)
    ///   - "smallest": Smallest k eigenvalues (by real part)
    /// * `k` - Number of eigenvalues for "largest"/"smallest" (default min(6, n))
    ///
    /// # Returns
    /// Dictionary with:
    /// - "values": Eigenvalues sorted descending (by real part for directed graphs)
    /// - "vectors": Unit eigenvectors aligned with "values" (None for directed graphs)
    /// - "nodes": Node IDs giving the order of eigenvector entries
    /// - "spectral_gap": λ₁ - λ₂ over the full spectrum (None if n < 2 or directed)
    ///
    /// # Errors
    /// - Empty graph
    /// - Invalid `which`
    /// - Eigenvalue computation failed to converge (directed graphs)
    #[pyo3(signature = (which="largest", k=None))]
    pub fn spectrum(&self, py: Python, which: &str, k: Option<usize>) -> PyResult<PyObject> {
        let count = spectral_count(which, k, self.nodes.len())?;
        let (node_ids, adj) = self.spectral_adjacency("spectrum")?;

        let result = PyDict::new(py);
        result.set_item("nodes", &node_ids)?;

        if self.directed {
            let mut values = spectral_complex_eigenvalues(adj.to_dense())?;
            values.sort_by(|a, b| b.re.total_cmp(&a.re).then(b.im.total_cmp(&a.im)));
            let selected = spectral_select(values, which, count, true);
            result.set_item("values", spectral_complex_list(py, &selected)?)?;
            result.set_item("vectors", py.None())?;
            result.set_item("spectral_gap", py.None())?;
        } else {
            let (pairs, top) = spectral_symmetric(&adj, which, count, true)?;
            let gap = (top.len() >= 2).then(|| top[0] - top[1]);
            let (values, vectors): (Vec<f64>, Vec<Vec<f64>>) = pairs.into_iter().unzip();
            result.set_item("values", values)?;
            result.set_item("vectors", vectors)?;
            result.set_item("spectral_gap", gap)?;
        }

        Ok(result.into())
    }

    /// Compute the spectrum of the graph Laplacian
    ///
    /// Uses `L = D - A`, where `A` is built as in `spectrum()` and `D` holds the row sums of
    /// `A` (out-degrees for directed graphs). Self-loops therefore cancel out of `L`. With
    /// `normalized=true`, returns the spectrum of `D^(-1/2) L D^(-1/2)`, with isolated nodes
    /// contributing a zero row and column. Both conventions match
    /// `networkx.laplacian_matrix` / `networkx.normalized_laplacian_matrix`.
    ///
    /// Directed graphs give a non-symmetric Laplacian whose eigenvalues are returned as
    /// complex numbers; "vectors" and "algebraic_connectivity" are None in that case.
    ///
    /// # Arguments
    /// * `which` - Which eigenvalues to compute:
    ///   - "all": All eigenvalues (dense O(n³))
    ///   - "largest": Largest k eigenvalues (by real part)
    ///   - "smallest": Smallest k eigenvalues (by real part)
    /// * `k` - Number of eigenvalues for "largest"/"smallest" (default min(6, n))
    /// * `normalized` - Use the symmetric normalized Laplacian
    ///
    /// # Returns
    /// Dictionary with:
    /// - "values": Eigenvalues sorted ascending (by real part for directed graphs)
    /// - "vectors": Unit eigenvectors aligned with "values" (None for directed graphs)
    /// - "nodes": Node IDs giving the order of eigenvector entries
    /// - "algebraic_connectivity": λ₂ over the full spectrum (None if n < 2 or directed)
    ///
    /// # Errors
    /// - Empty graph
    /// - Invalid `which`
    /// - Eigenvalue computation failed to converge (directed graphs)
    #[pyo3(signature = (which="smallest", k=None, normalized=false))]
    pub fn get_laplacian_spectrum(
        &self,
        py: Python,
        which: &str,
        k: Option<usize>,
        normalized: bool,
    ) -> PyResult<PyObject> {
        let count = spectral_count(which, k, self.nodes.len())?;
        let (node_ids, adj) = self.spectral_adjacency("Laplacian spectrum")?;
        let laplacian = spectral_laplacian(&adj, normalized);

        let result = PyDict::new(py);
        result.set_item("nodes", &node_ids)?;

        if self.directed {
            let mut values = spectral_complex_eigenvalues(laplacian.to_dense())?;
            values.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
            let selected = spectral_select(values, which, count, false);
            result.set_item("values", spectral_complex_list(py, &selected)?)?;
            result.set_item("vectors", py.None())?;
            result.set_item("algebraic_connectivity", py.None())?;
        } else {
            let (pairs, bottom) = spectral_symmetric(&laplacian, which, count, false)?;
            let connectivity = (bottom.len() >= 2).then(|| bottom[1]);
            let (values, vectors): (Vec<f64>, Vec<Vec<f64>>) = pairs.into_iter().unzip();
            result.set_item("values", values)?;
            result.set_item("vectors", vectors)?;
            result.set_item("algebraic_connectivity", connectivity)?;
        }

        Ok(result.into())
    }

    // ========== Community Detection ==========

    /// Get community membership using Edge Betweenness (Girvan-Newman) algorithm
    ///
    /// Iteratively removes edges with highest betweenness centrality to reveal communities.
    /// Uses Brandes' algorithm for efficient betweenness calculation.
    ///
    /// Algorithm:
    /// 1. Compute edge betweenness for all edges using Brandes' algorithm
    /// 2. Remove edge with highest betweenness
    /// 3. Recompute betweenness and check if modularity improved
    /// 4. Repeat until modularity stops improving or graph fully disconnected
    /// 5. Return partition with maximum modularity
    ///
    /// Complexity: O(m²n) where m = edges, n = nodes
    ///
    /// # Arguments
    /// * None - automatically finds best partition
    ///
    /// # Returns
    /// * HashMap mapping node_id -> community_id (0-indexed)
    ///
    /// # Errors
    /// * Returns error if graph is directed (requires undirected graph)
    ///
    /// # References
    /// Girvan & Newman. "Community structure in social and biological networks" (2002)
    /// Brandes. "A faster algorithm for betweenness centrality" (2001)
    #[inline]
    fn get_cmty_edge_btwns(&self) -> PyResult<FxHashMap<u64, usize>> {
        // Require undirected graph
        if self.is_directed() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Edge Betweenness requires an undirected graph",
            ));
        }

        // Same algorithm as cmty_girvan_newman(), so share its implementation: two
        // copies with different (hash-order) tie-breaking used to disagree on about
        // a fifth of small graphs. The first dendrogram entry is the best-modularity
        // partition; communities are numbered by their smallest node ID.
        let dendrogram = crate::algorithms::community::girvan_newman(self, None)?;
        let mut result: FxHashMap<u64, usize> = FxHashMap::default();
        if let Some(best) = dendrogram.first() {
            for (comm_id, members) in best.iter().enumerate() {
                for &node_id in members {
                    result.insert(node_id, comm_id);
                }
            }
        }
        Ok(result)
    }

    /// Get community membership using Leading Eigenvector (Newman) algorithm
    ///
    /// Spectral optimization using recursive bisection based on the leading eigenvector
    /// of the modularity matrix. Splits communities when modularity improves.
    ///
    /// Algorithm:
    /// 1. Start with all nodes in one community
    /// 2. Compute modularity matrix B_ij = A_ij - (k_i * k_j) / 2m
    /// 3. Find leading eigenvector using power iteration
    /// 4. Split by sign: positive → community 1, negative → community 2
    /// 5. Accept split if modularity improves
    /// 6. Recursively split each community
    ///
    /// Complexity: O(n²) per split, recursive
    ///
    /// # Arguments
    /// * None - automatically finds best hierarchical partition
    ///
    /// # Returns
    /// * HashMap mapping node_id -> community_id (0-indexed)
    ///
    /// # Errors
    /// * Returns error if graph is directed (requires undirected graph)
    ///
    /// # References
    /// Newman, M. E. J. "Finding community structure in networks using the
    /// eigenvectors of matrices" (2006)
    #[inline]
    fn get_cmty_l_eigenvec(&self) -> PyResult<FxHashMap<u64, usize>> {
        // Require undirected graph
        if self.is_directed() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Leading Eigenvector requires an undirected graph",
            ));
        }

        let n = self.num_nodes();
        if n == 0 {
            return Ok(FxHashMap::default());
        }

        // Special case: single node
        if n == 1 {
            let mut result = FxHashMap::default();
            if let Some(&node_id) = self.nodes.keys().next() {
                result.insert(node_id, 0);
            }
            return Ok(result);
        }

        // No edges: each node is its own community
        if self.num_edges() == 0 {
            let result: FxHashMap<u64, usize> = self
                .nodes
                .keys()
                .enumerate()
                .map(|(idx, &id)| (id, idx))
                .collect();
            return Ok(result);
        }

        // Start with all nodes in one community. An isolated node has a zero row in the
        // modularity matrix, so no split says anything about it: each gets its own community
        // (as in igraph) and is left out of the splitting
        let mut communities: FxHashMap<u64, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut node_ids: Vec<u64> = Vec::with_capacity(n);
        let mut next_community_id = 1;
        for &id in self.nodes.keys() {
            if self.degree(id) == 0 {
                communities.insert(id, next_community_id);
                next_community_id += 1;
            } else {
                communities.insert(id, 0);
                node_ids.push(id);
            }
        }

        // Recursive splitting
        let mut to_split: Vec<Vec<u64>> = Vec::with_capacity(n / 10);
        to_split.push(node_ids);

        while let Some(group) = to_split.pop() {
            if group.len() <= 1 {
                continue; // Can't split single node
            }

            // Try to split this group
            if let Some((group1, group2)) = self.try_split_eigenvector(&group)? {
                // Assign new community IDs
                let comm1_id = *communities.get(&group1[0]).unwrap();
                let comm2_id = next_community_id;
                next_community_id += 1;

                // Update communities
                for &node_id in &group1 {
                    communities.insert(node_id, comm1_id);
                }
                for &node_id in &group2 {
                    communities.insert(node_id, comm2_id);
                }

                // Add both groups for potential further splitting
                if group1.len() > 1 {
                    to_split.push(group1);
                }
                if group2.len() > 1 {
                    to_split.push(group2);
                }
            }
        }

        // Renumber communities to be contiguous
        let mut community_map: FxHashMap<usize, usize> =
            FxHashMap::with_capacity_and_hasher(n / 10, Default::default());
        let mut next_id = 0;

        for comm_id in communities.values() {
            if !community_map.contains_key(comm_id) {
                community_map.insert(*comm_id, next_id);
                next_id += 1;
            }
        }

        let result: FxHashMap<u64, usize> = communities
            .iter()
            .map(|(&node_id, old_comm)| (node_id, *community_map.get(old_comm).unwrap()))
            .collect();

        Ok(result)
    }

    /// Detect communities using the Louvain method (PyO3 wrapper).
    ///
    /// The Louvain method is a hierarchical multi-level optimization algorithm.
    /// It maximizes modularity through iterative local optimization and aggregation.
    ///
    /// # Arguments
    /// * `resolution` - Resolution parameter (default 1.0). Higher values find smaller communities.
    ///
    /// # Returns
    /// HashMap mapping node IDs to community IDs (0-indexed, contiguous).
    ///
    /// # Errors
    /// * Returns error if graph is directed (requires undirected graph)
    #[inline]
    fn get_cmty_louvain(&self, resolution: f64) -> PyResult<FxHashMap<u64, usize>> {
        if self.is_directed() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Louvain algorithm requires an undirected graph",
            ));
        }

        // Handle edge cases
        let n = self.num_nodes();
        if n == 0 {
            return Ok(FxHashMap::default());
        }

        if n == 1 {
            let mut result = FxHashMap::default();
            if let Some(&node_id) = self.nodes.keys().next() {
                result.insert(node_id, 0);
            }
            return Ok(result);
        }

        let m = self.num_edges() as f64;
        if m == 0.0 {
            // No edges - each node is its own community, numbered in node ID order
            let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
            ids.sort_unstable();
            return Ok(ids
                .into_iter()
                .enumerate()
                .map(|(idx, id)| (id, idx))
                .collect());
        }

        // Multi-level Louvain (local moving + aggregation); the fixed seed keeps it deterministic
        let (ids, membership) =
            crate::algorithms::community_detection::louvain_partition(self, resolution, 42);
        Ok(ids.into_iter().zip(membership).collect())
    }

    /// Detect communities using the Walktrap algorithm.
    ///
    /// This method uses random walks to compute distances between nodes and applies
    /// hierarchical clustering to find communities.
    ///
    /// # Arguments
    /// * `steps` - Number of random walk steps (default: 4)
    ///
    /// # Returns
    /// A mapping from node ID (String) to community ID (usize)
    #[inline]
    fn get_cmty_walktrap(&self, steps: usize) -> PyResult<FxHashMap<u64, usize>> {
        if self.is_directed() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Walktrap algorithm only works on undirected graphs",
            ));
        }

        // Handle edge cases
        if self.nodes.is_empty() {
            return Ok(FxHashMap::default());
        }

        if self.nodes.len() == 1 {
            let mut result = FxHashMap::default();
            result.insert(*self.nodes.keys().next().unwrap(), 0);
            return Ok(result);
        }

        // Cluster each connected component on its own: walks never cross between
        // components, and each component's share of the modularity depends only on
        // how its own nodes are split, so the best cut per component is also the
        // best overall. Community IDs run on from one component to the next.
        let components = self.find_connected_components();
        let mut members: Vec<Vec<u64>> = Vec::new();
        let mut slot: FxHashMap<usize, usize> = FxHashMap::default();
        for &node_id in self.nodes.keys() {
            let next = members.len();
            let s = *slot.entry(components[&node_id]).or_insert(next);
            if s == members.len() {
                members.push(Vec::new());
            }
            members[s].push(node_id);
        }
        // Work in node ID order, so that ties and numbering don't depend on hashing
        for node_ids in members.iter_mut() {
            node_ids.sort_unstable();
        }
        members.sort_unstable_by_key(|node_ids| node_ids[0]);

        // Twice the number of edges between distinct nodes
        let two_m: f64 = self
            .adjacency_list
            .iter()
            .map(|(u, neighbors)| neighbors.iter().filter(|v| *v != u).count() as f64)
            .sum();

        let mut result = FxHashMap::with_capacity_and_hasher(self.nodes.len(), Default::default());
        let mut offset = 0;
        for node_ids in &members {
            let partition = self.walktrap_component(node_ids, steps, two_m);
            for (&node_id, &c) in node_ids.iter().zip(&partition) {
                result.insert(node_id, offset + c);
            }
            offset += partition.iter().copied().max().map_or(0, |c| c + 1);
        }

        Ok(result)
    }

    // ========== Spanning Tree Algorithms ==========

    /// Find minimum or maximum spanning tree using Kruskal's algorithm
    ///
    /// Returns a vector of edge IDs that form the spanning tree.
    /// For a graph with n nodes, the MST will have exactly n-1 edges (if connected).
    ///
    /// # Arguments
    /// * `minimum` - If true, find minimum spanning tree; if false, find maximum
    /// * `weight_attr` - Optional attribute name for edge weights (default: uses edge.weight)
    ///
    /// # Returns
    /// Vector of edge IDs in the spanning tree, or empty vector if graph has < 2 nodes
    ///
    /// # Algorithm
    /// Time complexity: O(E log E) for sorting edges
    /// Space complexity: O(V) for union-find structure
    #[pyo3(signature = (minimum=true, weight_attr=None))]
    fn kruskal_mst_edges(
        &self,
        py: Python,
        minimum: bool,
        weight_attr: Option<&str>,
    ) -> PyResult<Vec<u64>> {
        let num_nodes = self.nodes.len();

        if num_nodes < 2 {
            return Ok(Vec::new());
        }

        let edges_needed = num_nodes - 1;
        let (_, positions) = crate::algorithms::csr::Positions::of_nodes(self);

        // (key, edge index), sorted by weight with ties in edge order. The key orders as
        // `f64::total_cmp()` orders the weights (largest first for a maximum tree)
        let mut order: Vec<(u64, u32)> = Vec::with_capacity(self.edges.len());
        for (k, edge) in self.edges.iter().enumerate() {
            let weight = if let Some(attr) = weight_attr {
                // Every edge must hold the attribute; "weight" falls back to the weight field
                crate::utils::require_named_edge_weight(py, edge, attr, "weight_attr")?
            } else {
                // Use edge.weight field, default to 1.0
                edge.weight.unwrap_or(1.0)
            };
            let bits = weight.to_bits();
            let key = if bits >> 63 == 1 {
                !bits
            } else {
                bits | 1 << 63
            };
            order.push((if minimum { key } else { !key }, k as u32));
        }
        // Edge order already sorts equal weights
        if order.windows(2).any(|pair| pair[0].0 != pair[1].0) {
            order.sort_unstable();
        }

        // Kruskal's algorithm, with union by size and path halving
        let mut parent: Vec<u32> = (0..num_nodes as u32).collect();
        let mut size = vec![1u32; num_nodes];
        let find = |parent: &mut Vec<u32>, mut x: u32| {
            while parent[x as usize] != x {
                parent[x as usize] = parent[parent[x as usize] as usize];
                x = parent[x as usize];
            }
            x
        };
        let mut mst_edges = Vec::with_capacity(edges_needed);
        for (_, k) in order {
            let edge = &self.edges[k as usize];
            let a = find(&mut parent, positions.get(edge.source));
            let b = find(&mut parent, positions.get(edge.target));
            if a != b {
                let (big, small) = if size[a as usize] >= size[b as usize] {
                    (a, b)
                } else {
                    (b, a)
                };
                parent[small as usize] = big;
                size[big as usize] += size[small as usize];
                mst_edges.push(edge.id);
                if mst_edges.len() == edges_needed {
                    break;
                }
            }
        }

        Ok(mst_edges)
    }

    /// Enumerate all simple paths between source and target nodes.
    ///
    /// A simple path is a path with no repeated nodes. Uses depth-first search
    /// with backtracking to explore all possibilities.
    ///
    /// # Arguments
    /// * `source` - Source node ID
    /// * `target` - Target node ID
    /// * `cutoff` - Optional maximum path length (number of edges). If None, no limit.
    ///
    /// # Returns
    /// Vec of paths, where each path is a Vec of node IDs
    ///
    /// # Algorithm
    /// - Uses DFS with backtracking
    /// - Tracks visited nodes to ensure "simple" property
    /// - Time complexity: O(n!) in worst case (all permutations)
    /// - Space complexity: O(n) for recursion stack
    ///
    /// # Example
    /// ```python
    /// # Find all simple paths from 'A' to 'D' with max length 4
    /// paths = graph.all_simple_paths(a_id, d_id, cutoff=4)
    /// ```
    #[pyo3(signature = (source, target, cutoff=None))]
    fn all_simple_paths(
        &self,
        source: u64,
        target: u64,
        cutoff: Option<usize>,
    ) -> PyResult<Vec<Vec<u64>>> {
        // Endpoints are node IDs, so unlabelled nodes work too
        for (role, id) in [("Source", source), ("Target", target)] {
            if !self.nodes.contains_key(&id) {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "{} node {} does not exist",
                    role, id
                )));
            }
        }
        if source == target {
            return Ok(vec![vec![source]]);
        }
        let neighbors = |node: u64| {
            self.adjacency_list
                .get(&node)
                .map_or(&[][..], Vec::as_slice)
        };
        // A path of n nodes may be extended only if it has fewer than `cutoff` edges
        let open = |path: &[u64]| cutoff.is_none_or(|max_edges| path.len() <= max_edges);

        // DFS with backtracking. The current path and, for each node on it, the neighbors not
        // yet tried live on the heap, so a path of millions of nodes can't overflow the stack.
        let mut paths = Vec::new();
        let mut path = vec![source];
        let mut visited = FxHashSet::from_iter([source]);
        let mut pending: Vec<&[u64]> = vec![if open(&path) { neighbors(source) } else { &[] }];
        while let Some(rest) = pending.last_mut() {
            let Some((&next, tail)) = rest.split_first() else {
                // Backtrack: remove the last node from the path and the visited set
                pending.pop();
                visited.remove(&path.pop().unwrap());
                continue;
            };
            *rest = tail;
            if next == target {
                paths.push([&path[..], &[next]].concat());
            } else if visited.insert(next) {
                path.push(next);
                pending.push(if open(&path) { neighbors(next) } else { &[] });
            }
        }

        Ok(paths)
    }

    /// Check if a sequence of nodes forms a simple path in the graph.
    ///
    /// A simple path is a sequence of nodes where:
    /// 1. All nodes exist in the graph
    /// 2. Consecutive nodes are connected by edges
    /// 3. No node appears more than once (no cycles)
    ///
    /// # Arguments
    /// * `nodes` - Sequence of node IDs to validate
    ///
    /// # Returns
    /// true if the sequence forms a valid simple path, false otherwise
    ///
    /// # Algorithm
    /// - O(n) time complexity where n = number of nodes in path
    /// - O(n) space complexity for tracking visited nodes
    ///
    /// # Example
    /// ```python
    /// # Check if ['A', 'B', 'C'] forms a simple path
    /// is_valid = graph.is_simple_path([a_id, b_id, c_id])
    /// ```
    #[inline]
    fn is_simple_path(&self, nodes: Vec<u64>) -> PyResult<bool> {
        // Nodes are IDs (Python resolves labels), so a digit-only label is never taken for an
        // ID or vice versa. Every node must exist and appear once, and each consecutive pair must
        // be joined by an edge (in that direction on directed graphs). Empty and one-node
        // sequences of existing nodes are trivially simple.
        let mut visited = FxHashSet::with_capacity_and_hasher(nodes.len(), Default::default());
        for &id in &nodes {
            if !self.nodes.contains_key(&id) || !visited.insert(id) {
                return Ok(false);
            }
        }
        Ok(nodes.windows(2).all(|pair| self.has_edge(pair[0], pair[1])))
    }
}

impl Graph {
    // ========== Creation-order Helpers ==========

    /// The node creation log, minus nodes that have since been deleted.
    ///
    /// The log itself is append-only (deletions don't touch it), so every reader
    /// filters against the live graph instead of reporting or selecting stale IDs.
    pub(crate) fn live_node_creation_order(&self) -> Vec<u64> {
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        self.node_creation_order
            .iter()
            .copied()
            .filter(|id| self.nodes.contains_key(id) && seen.insert(*id))
            .collect()
    }

    /// The edge creation log, minus edges that have since been deleted.
    pub(crate) fn live_edge_creation_order(&self) -> Vec<u64> {
        let live: FxHashSet<u64> = self.edges.iter().map(|e| e.id).collect();
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        self.edge_creation_order
            .iter()
            .copied()
            .filter(|id| live.contains(id) && seen.insert(*id))
            .collect()
    }

    // ========== Spectral Helpers ==========

    /// Node IDs in creation order (the row/column order of spectral matrices)
    ///
    /// Any node missing from the creation log is appended in ascending ID order so the
    /// ordering is always complete and deterministic.
    fn spectral_node_order(&self) -> Vec<u64> {
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        let mut order: Vec<u64> = self
            .node_creation_order
            .iter()
            .copied()
            .filter(|id| self.nodes.contains_key(id) && seen.insert(*id))
            .collect();

        if order.len() < self.nodes.len() {
            let mut rest: Vec<u64> = self
                .nodes
                .keys()
                .copied()
                .filter(|id| !seen.contains(id))
                .collect();
            rest.sort_unstable();
            order.extend(rest);
        }
        order
    }

    /// Weighted adjacency matrix for spectral methods
    ///
    /// Parallel edges sum their weights; an undirected self-loop adds its weight once
    /// to the diagonal.
    fn spectral_adjacency(&self, what: &str) -> PyResult<(Vec<u64>, CsrMatrix)> {
        let node_ids = self.spectral_node_order();
        let n = node_ids.len();

        if n == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot compute {} of empty graph",
                what
            )));
        }

        let node_to_idx: FxHashMap<u64, usize> = node_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let mut triplets = Vec::with_capacity(2 * self.edges.len());

        for edge in &self.edges {
            if let (Some(&i), Some(&j)) =
                (node_to_idx.get(&edge.source), node_to_idx.get(&edge.target))
            {
                let weight = edge.weight.unwrap_or(1.0);
                triplets.push((i, j, weight));
                if !self.directed && i != j {
                    triplets.push((j, i, weight));
                }
            }
        }

        Ok((node_ids, CsrMatrix::from_triplets(n, triplets)))
    }

    /// Bron-Kerbosch algorithm for finding maximal cliques (internal helper)
    ///
    /// # Arguments
    /// * `r` - Current clique being built
    /// * `p` - Candidate nodes that could extend the clique
    /// * `x` - Already processed nodes
    /// * `cliques` - Vector to store found maximal cliques
    fn bron_kerbosch_internal(
        &self,
        r: &mut FxHashSet<u64>,
        p: &mut FxHashSet<u64>,
        x: &mut FxHashSet<u64>,
        cliques: &mut Vec<Vec<u64>>,
    ) {
        if p.is_empty() && x.is_empty() {
            // Found a maximal clique
            let mut clique: Vec<u64> = r.iter().copied().collect();
            clique.sort_unstable();
            cliques.push(clique);
            return;
        }

        // Choose a pivot to minimize recursion
        let pivot = p.union(x).next().copied();

        let mut candidates: Vec<u64> = if let Some(pivot_node) = pivot {
            let pivot_neighbors: FxHashSet<u64> = self
                .adjacency_list
                .get(&pivot_node)
                .map(|neighbors| neighbors.iter().copied().collect())
                .unwrap_or_default();
            p.difference(&pivot_neighbors).copied().collect()
        } else {
            p.iter().copied().collect()
        };

        for v in candidates.drain(..) {
            let neighbors: FxHashSet<u64> = self
                .adjacency_list
                .get(&v)
                .map(|n| n.iter().copied().collect())
                .unwrap_or_default();

            r.insert(v);

            let mut new_p: FxHashSet<u64> = p.intersection(&neighbors).copied().collect();
            let mut new_x: FxHashSet<u64> = x.intersection(&neighbors).copied().collect();

            self.bron_kerbosch_internal(r, &mut new_p, &mut new_x, cliques);

            r.remove(&v);
            p.remove(&v);
            x.insert(v);
        }
    }

    /// Get the adjacency list (internal method)
    pub fn get_adjacency_list(&self) -> &FxHashMap<u64, Vec<u64>> {
        &self.adjacency_list
    }

    /// Raise `ValueError` if any label is already used in the graph or repeats within `labels`
    /// (so a generator can check every label before adding a node)
    pub(crate) fn check_new_labels(&self, labels: &[String]) -> PyResult<()> {
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        for label in labels {
            if self.node_labels.contains_key(label) || !seen.insert(label.as_str()) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node with label '{}' already exists",
                    label
                )));
            }
        }
        Ok(())
    }

    /// Get edges vector (internal method for algorithms)
    pub fn get_edges_internal(&self) -> &Vec<Edge> {
        &self.edges
    }

    /// The ID the next auto-assigned edge will get (above every edge ID ever used, including
    /// deleted ones)
    pub fn next_edge_id_internal(&self) -> u64 {
        self.next_edge_id
    }

    /// Create a new graph (public constructor for Rust code)
    pub fn new_rust(directed: bool, weighted: bool) -> Self {
        Graph {
            next_node_id: 1,
            nodes: FxHashMap::default(),
            node_labels: FxHashMap::default(),
            deleted_node_ids: FxHashSet::default(),
            edges: Vec::new(),
            next_edge_id: 1,
            deleted_edge_ids: FxHashSet::default(),
            adjacency_list: FxHashMap::default(),
            directed,
            weighted,
            selected_nodes: FxHashSet::default(),
            selected_edges: FxHashSet::default(),
            node_creation_order: Vec::new(),
            edge_creation_order: Vec::new(),
            edge_index: std::sync::OnceLock::new(),
            edge_scans: std::sync::atomic::AtomicU32::new(0),
            time: None,
            time_off: false,
            time_index: std::sync::OnceLock::new(),
            edge_key: None,
            key_index: FxHashMap::default(),
            key_off: false,
        }
    }

    /// Add a node (public method for Rust code)
    pub fn add_node_rust(&mut self, mut node: Node) -> PyResult<u64> {
        // Auto-assign node ID if it's 0
        let node_id = if node.id == 0 {
            let new_id = self.next_node_id;
            self.next_node_id += 1;
            node.id = new_id;
            new_id
        } else {
            if node.id >= self.next_node_id {
                self.next_node_id = node.id + 1;
            }
            node.id
        };

        if self.nodes.contains_key(&node_id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node with ID {} already exists",
                node_id
            )));
        }

        if let Some(ref label) = node.label {
            if self.node_labels.contains_key(label) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Node with label '{}' already exists",
                    label
                )));
            }
        }
        self.time_derived_node(&mut node)?;
        if let Some(ref label) = node.label {
            self.node_labels.insert(label.clone(), node_id);
        }

        self.adjacency_list.insert(node_id, Vec::new());
        self.nodes.insert(node_id, node);
        self.node_creation_order.push(node_id);

        Ok(node_id)
    }

    /// Add an edge (public method for Rust code)
    pub fn add_edge_rust(&mut self, mut edge: Edge) -> PyResult<u64> {
        let edge_id = if edge.id == 0 {
            let new_id = self.next_edge_id;
            self.next_edge_id += 1;
            edge.id = new_id;
            new_id
        } else {
            if edge.id >= self.next_edge_id {
                self.next_edge_id = edge.id + 1;
            }
            edge.id
        };

        if !self.nodes.contains_key(&edge.source) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Source node {} does not exist",
                edge.source
            )));
        }
        if !self.nodes.contains_key(&edge.target) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Target node {} does not exist",
                edge.target
            )));
        }
        self.time_derived_edge(&mut edge)?;

        self.adjacency_list
            .entry(edge.source)
            .or_default()
            .push(edge.target);

        if !self.directed {
            self.adjacency_list
                .entry(edge.target)
                .or_default()
                .push(edge.source);
        }

        self.push_edge(edge);
        self.edge_creation_order.push(edge_id);

        Ok(edge_id)
    }

    /// Add an edge without weight or attributes from `nodes[s]` to `nodes[t]` for each `(s, t)`
    /// in `pairs`, in order, as `add_edge_rust()` would one by one. `nodes` must be distinct
    /// IDs of nodes in the graph.
    pub(crate) fn add_plain_edges(&mut self, nodes: &[u64], pairs: &[(u32, u32)]) {
        // Gather the neighbor lists by position, so each edge doesn't pay for hash lookups
        let mut lists: Vec<Vec<u64>> = nodes
            .iter()
            .map(|id| std::mem::take(self.adjacency_list.get_mut(id).expect("a node's ID")))
            .collect();
        let mut added = vec![0usize; nodes.len()];
        for &(s, t) in pairs {
            added[s as usize] += 1;
            if !self.directed {
                added[t as usize] += 1;
            }
        }
        for (list, &count) in lists.iter_mut().zip(&added) {
            list.reserve(count);
        }
        self.edges.reserve(pairs.len());
        self.edge_creation_order.reserve(pairs.len());
        for &(s, t) in pairs {
            let (source, target) = (nodes[s as usize], nodes[t as usize]);
            lists[s as usize].push(target);
            if !self.directed {
                lists[t as usize].push(source);
            }
            let id = self.next_edge_id;
            self.next_edge_id += 1;
            let time = self.untimed_edge();
            self.push_edge(Edge {
                id,
                source,
                target,
                weight: None,
                attributes: None,
                types: 0,
                time,
                key: None,
            });
            self.edge_creation_order.push(id);
        }
        for (id, list) in nodes.iter().zip(lists) {
            *self.adjacency_list.get_mut(id).expect("a node's ID") = list;
        }
    }

    /// Remove an edge by ID (public method for Rust code)
    pub fn remove_edge_rust(&mut self, edge_id: u64) -> PyResult<()> {
        let edge_idx = self.edges.iter().position(|e| e.id == edge_id);

        if let Some(idx) = edge_idx {
            let edge = &self.edges[idx];
            let source = edge.source;
            let target = edge.target;

            // Remove from adjacency list
            if let Some(neighbors) = self.adjacency_list.get_mut(&source) {
                neighbors.retain(|&n| n != target);
            }

            if !self.directed {
                if let Some(neighbors) = self.adjacency_list.get_mut(&target) {
                    neighbors.retain(|&n| n != source);
                }
            }

            // Remove edge
            self.edges.remove(idx);
            self.invalidate_edge_index();
            self.deleted_edge_ids.insert(edge_id);

            Ok(())
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Edge {} not found",
                edge_id
            )))
        }
    }

    /// Remove a node by ID (public method for Rust code)
    pub fn remove_node_rust(&mut self, node_id: u64) -> PyResult<()> {
        if !self.nodes.contains_key(&node_id) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Node {} not found",
                node_id
            )));
        }

        // Remove all edges connected to this node
        let mut edges_to_remove = Vec::new();
        for edge in &self.edges {
            if edge.source == node_id || edge.target == node_id {
                edges_to_remove.push(edge.id);
            }
        }

        for edge_id in edges_to_remove {
            self.remove_edge_rust(edge_id)?;
        }

        // Remove from adjacency list
        self.adjacency_list.remove(&node_id);

        // Remove node from other nodes' adjacency lists
        for neighbors in self.adjacency_list.values_mut() {
            neighbors.retain(|&n| n != node_id);
        }

        // Remove node
        if let Some(node) = self.nodes.remove(&node_id) {
            if let Some(label) = &node.label {
                self.node_labels.remove(label);
            }
        }

        self.deleted_node_ids.insert(node_id);

        Ok(())
    }

    /// Remove the edges with these IDs in one O(V + E) pass, leaving the graph as calling
    /// `remove_edge_rust()` on each in turn would: every adjacency entry joining an edge's ends
    /// goes, parallel edges' included (IDs that aren't edges are ignored)
    pub(crate) fn remove_edges_rust(&mut self, ids: &FxHashSet<u64>) {
        if ids.is_empty() {
            return;
        }
        let mut dropped: FxHashMap<u64, FxHashSet<u64>> = FxHashMap::default();
        let directed = self.directed;
        let deleted_edge_ids = &mut self.deleted_edge_ids;
        self.edges.retain(|e| {
            if !ids.contains(&e.id) {
                return true;
            }
            dropped.entry(e.source).or_default().insert(e.target);
            if !directed {
                dropped.entry(e.target).or_default().insert(e.source);
            }
            deleted_edge_ids.insert(e.id);
            false
        });
        for (node_id, gone) in dropped {
            if let Some(neighbors) = self.adjacency_list.get_mut(&node_id) {
                neighbors.retain(|n| !gone.contains(n));
            }
        }
        self.invalidate_edge_index();
    }

    /// Remove these nodes and their edges in one O(V + E) pass, leaving the graph as calling
    /// `remove_node_rust()` on each in turn would (IDs that aren't nodes are ignored)
    pub(crate) fn remove_nodes_rust(&mut self, ids: &FxHashSet<u64>) {
        if ids.is_empty() {
            return;
        }
        let deleted_edge_ids = &mut self.deleted_edge_ids;
        self.edges.retain(|e| {
            let incident = ids.contains(&e.source) || ids.contains(&e.target);
            if incident {
                deleted_edge_ids.insert(e.id);
            }
            !incident
        });
        for node_id in ids {
            if let Some(node) = self.nodes.remove(node_id) {
                if let Some(label) = &node.label {
                    self.node_labels.remove(label);
                }
                self.adjacency_list.remove(node_id);
                self.deleted_node_ids.insert(*node_id);
            }
        }
        for neighbors in self.adjacency_list.values_mut() {
            neighbors.retain(|n| !ids.contains(n));
        }
        self.invalidate_edge_index();
    }

    /// Get degree of a node (public method for Rust code)
    pub fn degree_rust(&self, node_id: u64) -> usize {
        self.adjacency_list
            .get(&node_id)
            .map(|neighbors| neighbors.len())
            .unwrap_or(0)
    }

    /// Get in-degree of a node (public method for Rust code)
    pub fn get_in_degree(&self, node_id: u64) -> usize {
        if !self.directed {
            return self.degree_rust(node_id);
        }
        // Counted once in the edge index rather than scanning every edge
        self.edge_index()
            .in_degree
            .get(&node_id)
            .copied()
            .unwrap_or(0)
    }

    /// Get out-degree of a node (public method for Rust code)
    pub fn get_out_degree(&self, node_id: u64) -> usize {
        // A directed adjacency list has one entry per outgoing edge (parallel edges and
        // self-loops included), so its length is the out-degree
        self.degree_rust(node_id)
    }

    /// Get nodes hashmap (public method for Rust code)
    pub fn get_nodes(&self) -> &FxHashMap<u64, Node> {
        &self.nodes
    }

    /// Check if there's an edge between two nodes
    #[inline]
    pub(crate) fn has_edge(&self, source: u64, target: u64) -> bool {
        if let Some(neighbors) = self.adjacency_list.get(&source) {
            neighbors.contains(&target)
        } else {
            false
        }
    }

    /// Generate all k-combinations of elements
    /// Helper function for Johnson graph generation
    #[inline]
    fn generate_combinations<T: Clone>(elements: &[T], k: usize) -> Vec<Vec<T>> {
        if k == 0 {
            return vec![vec![]];
        }
        if k > elements.len() {
            return vec![];
        }
        if k == elements.len() {
            return vec![elements.to_vec()];
        }

        // Estimate capacity: binomial coefficient C(n,k) ≈ n^k/k! for small k
        let n = elements.len();
        let estimated_size = if k <= 3 {
            match k {
                1 => n,
                2 => n * (n - 1) / 2,
                3 => n * (n - 1) * (n - 2) / 6,
                _ => 100,
            }
        } else {
            100 // Reasonable default for larger k
        };
        let mut result = Vec::with_capacity(estimated_size);

        // Generate combinations recursively
        fn combine<T: Clone>(
            elements: &[T],
            k: usize,
            start: usize,
            current: &mut Vec<T>,
            result: &mut Vec<Vec<T>>,
        ) {
            if current.len() == k {
                result.push(current.clone());
                return;
            }

            for i in start..elements.len() {
                current.push(elements[i].clone());
                combine(elements, k, i + 1, current, result);
                current.pop();
            }
        }

        let mut current = Vec::with_capacity(k);
        combine(elements, k, 0, &mut current, &mut result);
        result
    }

    /// Try to split a group of nodes by the sign of the leading eigenvector of its
    /// generalized modularity matrix. Returns the two sides if the split raises modularity,
    /// None otherwise
    fn try_split_eigenvector(&self, nodes: &[u64]) -> PyResult<Option<(Vec<u64>, Vec<u64>)>> {
        // Entries this small are rounding noise around zero, so the eigenvector says nothing
        // about those nodes (which side they would get depends on the arbitrary sign of the
        // vector). They join whichever side gives the larger gain
        const ZERO: f64 = 1e-9;

        let m = self.num_edges() as f64;
        if nodes.len() <= 1 || m == 0.0 {
            return Ok(None);
        }
        let b = self.group_modularity_matrix(nodes, m);

        let Some((value, eigenvector)) = leading_eigenpair(&b)? else {
            return Ok(None);
        };
        if value <= 1e-10 {
            return Ok(None);
        }

        // Split vector s of +1 and -1; sᵀ B^(g) s is 4m times the split's modularity gain
        let mut bs = vec![0.0; nodes.len()];
        let mut split = |zero_side: f64| {
            let s: Vec<f64> = eigenvector
                .iter()
                .map(|&v| match v {
                    v if v > ZERO => 1.0,
                    v if v < -ZERO => -1.0,
                    _ => zero_side,
                })
                .collect();
            b.apply(&s, &mut bs);
            let gain: f64 = s.iter().zip(&bs).map(|(x, y)| x * y).sum();
            (s, gain)
        };
        let (mut s, mut gain) = split(1.0);
        if eigenvector.iter().any(|v| v.abs() <= ZERO) {
            let (other, other_gain) = split(-1.0);
            if other_gain > gain {
                (s, gain) = (other, other_gain);
            }
        }
        // A one-sided s has zero gain, since the rows of B^(g) sum to zero
        if gain <= 1e-8 || s.iter().all(|&x| x == s[0]) {
            return Ok(None);
        }

        let (mut group1, mut group2) = (Vec::new(), Vec::new());
        for (&node_id, &side) in nodes.iter().zip(&s) {
            if side > 0.0 {
                group1.push(node_id);
            } else {
                group2.push(node_id);
            }
        }
        Ok(Some((group1, group2)))
    }

    /// Generalized modularity matrix of a group of nodes (Newman 2006, Eq. 5):
    /// B^(g)_ij = B_ij - δ_ij Σ_k B_ik over the group, with B_ij = A_ij - k_i k_j / 2m.
    /// Kept as the sparse part A_ij - δ_ij Σ_k B_ik plus the rank-one term -k kᵀ / 2m, so
    /// applying it costs O(n + m) rather than O(n²)
    fn group_modularity_matrix(&self, nodes: &[u64], m: f64) -> RankOneUpdate {
        let n = nodes.len();
        let node_to_idx: FxHashMap<u64, usize> =
            FxHashMap::from_iter(nodes.iter().enumerate().map(|(idx, &id)| (id, idx)));
        let degrees: Vec<f64> = nodes.iter().map(|&id| self.degree(id) as f64).collect();
        let group_degree: f64 = degrees.iter().sum();

        let mut triplets = Vec::new();
        let mut local: Vec<usize> = Vec::new();
        for (i, &node_id) in nodes.iter().enumerate() {
            // A_ij is 1 if j is a neighbor at all, however many parallel edges there are
            local.clear();
            if let Some(neighbors) = self.adjacency_list.get(&node_id) {
                local.extend(
                    neighbors
                        .iter()
                        .filter_map(|nbr| node_to_idx.get(nbr).copied()),
                );
            }
            local.sort_unstable();
            local.dedup();
            triplets.extend(local.iter().map(|&j| (i, j, 1.0)));
            let row_sum = local.len() as f64 - degrees[i] * group_degree / (2.0 * m);
            triplets.push((i, i, -row_sum));
        }

        RankOneUpdate {
            base: CsrMatrix::from_triplets(n, triplets),
            u: degrees,
            scale: -1.0 / (2.0 * m),
        }
    }

    /// Each node's residual neighbors for a max-flow on `capacity`: the other end of every
    /// capacity entry, either way round, since pushing flow along (a, b) opens (b, a)
    fn residual_neighbors(capacity: &FxHashMap<(u64, u64), usize>) -> FxHashMap<u64, Vec<u64>> {
        let mut nbrs: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        for &(a, b) in capacity.keys() {
            nbrs.entry(a).or_default().push(b);
            nbrs.entry(b).or_default().push(a);
        }
        for list in nbrs.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        nbrs
    }

    /// Edmonds-Karp max flow from `source` to `sink` on `residual`, which starts as the
    /// capacities and ends as the residual capacities. Returns the flow value and each node's
    /// residual neighbors. The value, and the nodes `source` can still reach afterwards, are
    /// the same whichever augmenting paths are taken.
    fn saturate(
        source: u64,
        sink: u64,
        residual: &mut FxHashMap<(u64, u64), usize>,
    ) -> (usize, FxHashMap<u64, Vec<u64>>) {
        let nbrs = Self::residual_neighbors(residual);
        let mut max_flow = 0;
        loop {
            // Find augmenting path using BFS
            let path = Self::bfs_augmenting_path(source, sink, residual, &nbrs);
            if path.is_empty() {
                break; // No more augmenting paths
            }

            // Find minimum capacity along the path
            let mut path_flow = usize::MAX;
            for i in 0..path.len() - 1 {
                let edge_key = (path[i], path[i + 1]);
                let cap = residual.get(&edge_key).copied().unwrap_or(0);
                path_flow = path_flow.min(cap);
            }

            // Update residual capacities (decrease forward, increase backward for reversal)
            for i in 0..path.len() - 1 {
                let forward_key = (path[i], path[i + 1]);
                let backward_key = (path[i + 1], path[i]);
                *residual.entry(forward_key).or_insert(0) -= path_flow;
                *residual.entry(backward_key).or_insert(0) += path_flow;
            }

            max_flow += path_flow;
        }
        (max_flow, nbrs)
    }

    /// Shortest augmenting path from `source` to `sink` (BFS over the residual neighbors with
    /// capacity left), or an empty path when there is none
    fn bfs_augmenting_path(
        source: u64,
        sink: u64,
        residual: &FxHashMap<(u64, u64), usize>,
        nbrs: &FxHashMap<u64, Vec<u64>>,
    ) -> Vec<u64> {
        let mut visited = FxHashSet::default();
        let mut parent: FxHashMap<u64, u64> = FxHashMap::default();
        let mut queue = std::collections::VecDeque::new();

        visited.insert(source);
        queue.push_back(source);

        while let Some(current) = queue.pop_front() {
            if current == sink {
                // Reconstruct path
                let mut path = vec![current];
                let mut node = current;

                while let Some(&p) = parent.get(&node) {
                    path.push(p);
                    node = p;
                }

                path.reverse();
                return path;
            }

            // Explore neighbors with residual capacity > 0
            for &other_node in nbrs.get(&current).map_or(&[][..], Vec::as_slice) {
                let capacity = residual.get(&(current, other_node)).copied().unwrap_or(0);
                if capacity > 0 && visited.insert(other_node) {
                    parent.insert(other_node, current);
                    queue.push_back(other_node);
                }
            }
        }

        Vec::new() // No path found
    }

    /// The nodes `source` reaches over residual capacity left after `saturate()`
    fn residual_reachable(
        source: u64,
        residual: &FxHashMap<(u64, u64), usize>,
        nbrs: &FxHashMap<u64, Vec<u64>>,
    ) -> FxHashSet<u64> {
        let mut reachable = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(source);
        reachable.insert(source);
        while let Some(current) = queue.pop_front() {
            for &other_node in nbrs.get(&current).map_or(&[][..], Vec::as_slice) {
                let cap = residual.get(&(current, other_node)).copied().unwrap_or(0);
                if cap > 0 && reachable.insert(other_node) {
                    queue.push_back(other_node);
                }
            }
        }
        reachable
    }

    /// Helper for cohesive_blocks: the cohesive blocks of a connected subgraph
    fn cohesive_blocks_for_subgraph(&self, nodes: &[u64]) -> PyResult<CohesiveBlocks> {
        Ok(crate::algorithms::connectivity_extras::cohesive_blocks_of(
            self, nodes,
        ))
    }

    /// Find minimal k-separators in a subgraph
    ///
    /// A k-separator is a set of k nodes whose removal disconnects the subgraph.
    /// A minimal separator has no proper subset that is also a separator.
    pub(crate) fn find_minimal_separators(
        &self,
        nodes: &[u64],
        k: usize,
    ) -> PyResult<Vec<Vec<u64>>> {
        let n = nodes.len();
        let mut separators = Vec::new();

        if k == 0 || k >= n {
            return Ok(separators);
        }

        // For small k, we can enumerate candidate separators
        // For k=1: find articulation points
        if k == 1 {
            let articulation_points = self.find_articulation_points_in_subgraph(nodes);
            for node in articulation_points {
                separators.push(vec![node]);
            }
            return Ok(separators);
        }

        // For k > 1: use connectivity checks to find separators
        // Strategy: For each pair of non-adjacent nodes, find min-cut
        // If min-cut size == k, those cut nodes form a k-separator
        let node_set: FxHashSet<u64> = nodes.iter().copied().collect();
        let mut candidate_separators = FxHashSet::default();

        for i in 0..n {
            for j in (i + 1)..n {
                let u = nodes[i];
                let v = nodes[j];

                // Skip if adjacent
                if self.has_edge(u, v) {
                    continue;
                }

                // Find connectivity between u and v in this subgraph
                let conn = self.node_connectivity_between_in_subgraph(u, v, &node_set)?;

                if conn == k {
                    // Find the actual separator (min-cut) between u and v
                    let separator = self.find_min_node_cut_in_subgraph(u, v, &node_set)?;

                    if separator.len() == k {
                        let mut sep_sorted = separator.clone();
                        sep_sorted.sort_unstable();
                        candidate_separators.insert(sep_sorted);
                    }
                }
            }
        }

        // Filter to only minimal separators
        let all_seps: Vec<Vec<u64>> = candidate_separators.into_iter().collect();
        for sep in &all_seps {
            let is_minimal = !all_seps.iter().any(|other_sep| {
                other_sep != sep && other_sep.iter().all(|node| sep.contains(node))
            });

            if is_minimal {
                separators.push(sep.clone());
            }
        }

        Ok(separators)
    }

    /// Compute node connectivity of an induced subgraph
    pub(crate) fn induced_subgraph_connectivity(&self, nodes: &[u64]) -> PyResult<usize> {
        let n = nodes.len();

        if n <= 1 {
            return Ok(0);
        }

        if n == 2 {
            return Ok(if self.has_edge(nodes[0], nodes[1]) {
                1
            } else {
                0
            });
        }

        // If this is the whole graph, use the efficient global method
        if n == self.num_nodes() {
            return self.node_connectivity();
        }

        // Check if subgraph is connected
        let mut node_set = FxHashSet::with_capacity_and_hasher(n, Default::default());
        node_set.extend(nodes.iter().copied());
        if !self.is_subgraph_connected(&node_set) {
            return Ok(0);
        }

        // Check if complete
        let mut edge_count = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                if self.has_edge(nodes[i], nodes[j]) {
                    edge_count += 1;
                }
            }
        }
        let max_edges = n * (n - 1) / 2;
        if edge_count == max_edges {
            return Ok(n - 1);
        }

        // Find minimum degree in subgraph
        let mut min_degree = usize::MAX;
        for &node in nodes {
            let degree = self
                .adjacency_list
                .get(&node)
                .map(|neighbors| neighbors.iter().filter(|&&n| node_set.contains(&n)).count())
                .unwrap_or(0);
            min_degree = min_degree.min(degree);
        }

        if min_degree == 1 {
            return Ok(1);
        }

        // Compute connectivity between non-adjacent pairs; only the first k + 1 nodes
        // need to be sources (Even 1975), k being the smallest degree or value so far
        let mut min_connectivity = usize::MAX;
        for i in 0..n {
            if i > min_degree.min(min_connectivity) {
                break;
            }
            for j in (i + 1)..n {
                let u = nodes[i];
                let v = nodes[j];

                if !self.has_edge(u, v) {
                    let conn = self.node_connectivity_between_in_subgraph(u, v, &node_set)?;
                    min_connectivity = min_connectivity.min(conn);

                    if min_connectivity == 1 {
                        return Ok(1);
                    }
                }
            }
        }

        if min_connectivity == usize::MAX {
            Ok(n - 1)
        } else {
            Ok(min_connectivity)
        }
    }

    /// Check if a subgraph defined by node set is connected
    pub(crate) fn is_subgraph_connected(&self, node_set: &FxHashSet<u64>) -> bool {
        if node_set.is_empty() {
            return true;
        }

        let start = *node_set.iter().next().unwrap();
        let mut visited = FxHashSet::with_capacity_and_hasher(node_set.len(), Default::default());
        let mut queue = std::collections::VecDeque::with_capacity(node_set.len());

        visited.insert(start);
        queue.push_back(start);

        while let Some(current) = queue.pop_front() {
            if let Some(neighbors) = self.adjacency_list.get(&current) {
                for &neighbor in neighbors {
                    if node_set.contains(&neighbor) && !visited.contains(&neighbor) {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        visited.len() == node_set.len()
    }

    /// Find connected components within a subgraph
    pub(crate) fn find_components_in_subgraph(&self, nodes: &[u64]) -> Vec<Vec<u64>> {
        let n = nodes.len();
        let mut node_set = FxHashSet::with_capacity_and_hasher(n, Default::default());
        node_set.extend(nodes.iter().copied());
        let mut visited = FxHashSet::with_capacity_and_hasher(n, Default::default());
        let mut components = Vec::with_capacity(n.min(4));

        for &node in nodes {
            if visited.contains(&node) {
                continue;
            }

            let mut component = Vec::with_capacity(n);
            let mut queue = std::collections::VecDeque::with_capacity(n);

            visited.insert(node);
            queue.push_back(node);

            while let Some(current) = queue.pop_front() {
                component.push(current);

                if let Some(neighbors) = self.adjacency_list.get(&current) {
                    for &neighbor in neighbors {
                        if node_set.contains(&neighbor) && !visited.contains(&neighbor) {
                            visited.insert(neighbor);
                            queue.push_back(neighbor);
                        }
                    }
                }
            }

            components.push(component);
        }

        components
    }

    /// Find articulation points (cut vertices) in a subgraph
    fn find_articulation_points_in_subgraph(&self, nodes: &[u64]) -> Vec<u64> {
        let n = nodes.len();
        let mut node_set = FxHashSet::with_capacity_and_hasher(n, Default::default());
        node_set.extend(nodes.iter().copied());
        let mut articulation_points = Vec::with_capacity(n);

        if n <= 2 {
            return articulation_points;
        }

        for &candidate in nodes {
            // Remove candidate and check if subgraph becomes disconnected
            let mut remaining = Vec::with_capacity(n - 1);
            remaining.extend(nodes.iter().filter(|&&n| n != candidate).copied());

            let mut remaining_set = FxHashSet::with_capacity_and_hasher(n - 1, Default::default());
            remaining_set.extend(remaining.iter().copied());

            if !self.is_subgraph_connected(&remaining_set) {
                articulation_points.push(candidate);
            }
        }

        articulation_points
    }

    /// Compute node connectivity between two nodes in a subgraph
    pub(crate) fn node_connectivity_between_in_subgraph(
        &self,
        source: u64,
        target: u64,
        node_set: &FxHashSet<u64>,
    ) -> PyResult<usize> {
        if !node_set.contains(&source) || !node_set.contains(&target) {
            return Ok(0);
        }

        if source == target {
            return Ok(0);
        }

        // Check direct connection
        if self.has_edge(source, target) {
            // Still need to check if there's a path without the direct edge
            // by computing node connectivity properly
        }

        // Transform graph for node connectivity: split each node except source/target
        let mut capacity: FxHashMap<(u64, u64), usize> = FxHashMap::default();

        // Use large offset to avoid ID collisions
        let offset = 1_000_000_000u64;

        // Split internal nodes (not source or target)
        for &node in node_set.iter() {
            if node != source && node != target {
                let v_in = offset + node * 2;
                let v_out = offset + node * 2 + 1;
                capacity.insert((v_in, v_out), 1);
            }
        }

        // Map edges in the subgraph to the transformed graph
        for &from in node_set.iter() {
            if let Some(neighbors) = self.adjacency_list.get(&from) {
                for &to in neighbors {
                    if !node_set.contains(&to) {
                        continue;
                    }

                    let from_node = if from == source || from == target {
                        from
                    } else {
                        offset + from * 2 + 1 // out-node
                    };

                    let to_node = if to == source || to == target {
                        to
                    } else {
                        offset + to * 2 // in-node
                    };

                    *capacity.entry((from_node, to_node)).or_insert(0) += 1;
                }
            }
        }

        // Run Ford-Fulkerson to find max flow
        let max_flow = self.ford_fulkerson_on_capacity_graph(source, target, &capacity);

        Ok(max_flow)
    }

    /// Find minimum node cut between two nodes in a subgraph
    /// Returns the set of nodes whose removal disconnects source from target
    fn find_min_node_cut_in_subgraph(
        &self,
        source: u64,
        target: u64,
        node_set: &FxHashSet<u64>,
    ) -> PyResult<Vec<u64>> {
        // Compute max flow first
        let max_flow = self.node_connectivity_between_in_subgraph(source, target, node_set)?;

        if max_flow == 0 {
            return Ok(vec![]);
        }

        // Transform graph and compute residual graph after max flow
        let mut capacity: FxHashMap<(u64, u64), usize> = FxHashMap::default();

        // Use large offset to avoid ID collisions
        let offset = 1_000_000_000u64;

        for &node in node_set.iter() {
            if node != source && node != target {
                let v_in = offset + node * 2;
                let v_out = offset + node * 2 + 1;
                capacity.insert((v_in, v_out), 1);
            }
        }

        for &from in node_set.iter() {
            if let Some(neighbors) = self.adjacency_list.get(&from) {
                for &to in neighbors {
                    if !node_set.contains(&to) {
                        continue;
                    }

                    let from_node = if from == source || from == target {
                        from
                    } else {
                        offset + from * 2 + 1
                    };

                    let to_node = if to == source || to == target {
                        to
                    } else {
                        offset + to * 2
                    };

                    capacity.insert((from_node, to_node), usize::MAX);
                }
            }
        }

        // Run max flow to get residual graph
        let mut residual = capacity;
        let (_, nbrs) = Self::saturate(source, target, &mut residual);

        // Find min-cut: nodes reachable from source in residual graph
        let reachable_from_source = Self::residual_reachable(source, &residual, &nbrs);

        // Min-cut nodes are those where v_in is reachable but v_out is not
        let mut cut_nodes = Vec::new();
        for &node in node_set.iter() {
            if node == source || node == target {
                continue;
            }

            let v_in = offset + node * 2;
            let v_out = offset + node * 2 + 1;

            if reachable_from_source.contains(&v_in) && !reachable_from_source.contains(&v_out) {
                cut_nodes.push(node);
            }
        }

        Ok(cut_nodes)
    }

    /// Ford-Fulkerson max flow on a capacity graph
    fn ford_fulkerson_on_capacity_graph(
        &self,
        source: u64,
        sink: u64,
        capacity: &FxHashMap<(u64, u64), usize>,
    ) -> usize {
        let mut residual = capacity.clone();
        Self::saturate(source, sink, &mut residual).0
    }

    // ===== Walktrap Helper Methods =====

    /// Find connected components using BFS
    fn find_connected_components(&self) -> FxHashMap<u64, usize> {
        let mut components = FxHashMap::default();
        let mut visited = FxHashSet::default();
        let mut component_id = 0;

        for &start_node in self.nodes.keys() {
            if visited.contains(&start_node) {
                continue;
            }

            // BFS from this node
            let mut queue = vec![start_node];
            visited.insert(start_node);
            components.insert(start_node, component_id);

            while let Some(node) = queue.pop() {
                if let Some(neighbors) = self.adjacency_list.get(&node) {
                    for &neighbor in neighbors {
                        if !visited.contains(&neighbor) {
                            visited.insert(neighbor);
                            components.insert(neighbor, component_id);
                            queue.push(neighbor);
                        }
                    }
                }
            }

            component_id += 1;
        }

        components
    }

    /// Weighted version of `random_walk()`: from each node, step to a neighbor
    /// with probability proportional to the total weight of the edges leading
    /// there (in the direction `mode` allows). Zero-weight edges are never taken,
    /// and a node whose edges all weigh zero counts as stuck. `mode` and `stuck`
    /// are already validated.
    fn weighted_random_walk(
        &self,
        start: u64,
        steps: usize,
        mode: &str,
        stuck: &str,
        rng: &mut ChaCha8Rng,
    ) -> PyResult<Vec<u64>> {
        // Candidate steps per node, in edge order, with parallel edges merged
        let (forward, backward) = match (self.directed, mode) {
            (false, _) | (true, "all") => (true, true),
            (true, "out") => (true, false),
            _ => (false, true),
        };
        let mut steps_from: FxHashMap<u64, Vec<(u64, f64)>> = FxHashMap::default();
        let mut add = |from: u64, to: u64, w: f64| {
            let list = steps_from.entry(from).or_default();
            match list.iter_mut().find(|(v, _)| *v == to) {
                Some(entry) => entry.1 += w,
                None => list.push((to, w)),
            }
        };
        for e in &self.edges {
            let w = e.weight.unwrap_or(1.0);
            if w.is_nan() || w < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "A weighted random walk needs non-negative edge weights",
                ));
            }
            if w == 0.0 {
                continue;
            }
            if forward {
                add(e.source, e.target, w);
            }
            // a self-loop is one way to stay put, however it is read
            if backward && e.source != e.target {
                add(e.target, e.source, w);
            }
        }

        let mut path = vec![start];
        let mut current = start;
        for _ in 0..steps {
            let choices = steps_from.get(&current).map(Vec::as_slice).unwrap_or(&[]);
            if choices.is_empty() {
                if stuck == "error" {
                    return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                        "Random walk got stuck at vertex with no neighbors".to_string(),
                    ));
                }
                break;
            }
            let total: f64 = choices.iter().map(|&(_, w)| w).sum();
            let mut r = rng.gen::<f64>() * total;
            // fall back to the last choice if rounding leaves r just above zero
            let mut next = choices[choices.len() - 1].0;
            for &(v, w) in choices {
                if r < w {
                    next = v;
                    break;
                }
                r -= w;
            }
            path.push(next);
            current = next;
        }
        Ok(path)
    }

    /// Helper: compute HITS (Hyperlink-Induced Topic Search) scores
    /// Returns (authorities, hubs)
    ///
    /// Each arc u -> v contributes its weight (1 if unweighted) to the link
    /// matrix, so parallel arcs add up, as in NetworkX. Both vectors are updated
    /// from the previous round's values and rescaled to unit Euclidean length.
    fn compute_hits(
        &self,
        max_iter: usize,
        tol: f64,
        weighted: bool,
    ) -> PyResult<(FxHashMap<u64, f64>, FxHashMap<u64, f64>)> {
        if !self.directed {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "HITS algorithm requires a directed graph",
            ));
        }
        use crate::algorithms::csr::Positions;
        use rayon::prelude::*;
        let (ids, positions) = Positions::of_nodes(self);
        let n = ids.len();
        if n == 0 {
            return Ok((FxHashMap::default(), FxHashMap::default()));
        }

        // Arc weights, summed over parallel arcs, as rows: each node's arcs out, and in
        let mut arcs: Vec<(u32, u32, f64)> = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let w = if weighted {
                e.weight.unwrap_or(1.0)
            } else {
                1.0
            };
            if w < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "HITS needs non-negative edge weights",
                ));
            }
            arcs.push((positions.get(e.source), positions.get(e.target), w));
        }
        arcs.sort_unstable_by_key(|&(u, v, _)| (u, v));
        arcs.dedup_by(|later, kept| {
            let same = (later.0, later.1) == (kept.0, kept.1);
            if same {
                kept.2 += later.2;
            }
            same
        });
        let rows = |arcs: &[(u32, u32, f64)], from: fn(&(u32, u32, f64)) -> (u32, u32)| {
            let mut start = vec![0usize; n + 1];
            for arc in arcs {
                start[from(arc).0 as usize + 1] += 1;
            }
            for i in 0..n {
                start[i + 1] += start[i];
            }
            let mut fill = start[..n].to_vec();
            let mut ends = vec![(0u32, 0.0); arcs.len()];
            for arc in arcs {
                let (row, end) = from(arc);
                ends[fill[row as usize]] = (end, arc.2);
                fill[row as usize] += 1;
            }
            (start, ends)
        };
        let out = rows(&arcs, |&(u, v, _)| (u, v));
        let inn = rows(&arcs, |&(u, v, _)| (v, u));
        // Each node's sum over its row of the weight times the other end's score
        let pull = |(start, ends): &(Vec<usize>, Vec<(u32, f64)>), x: &[f64], into: &mut [f64]| {
            into.par_iter_mut()
                .enumerate()
                .with_min_len(1024)
                .for_each(|(i, sum)| {
                    *sum = ends[start[i]..start[i + 1]]
                        .iter()
                        .map(|&(j, w)| w * x[j as usize])
                        .sum();
                });
        };

        let normalize = |x: &mut [f64]| {
            let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                x.iter_mut().for_each(|v| *v *= inv);
            }
        };

        // Start from all ones
        let mut auth = vec![1.0; n];
        let mut hub = vec![1.0; n];
        let mut new_auth = vec![0.0; n];
        let mut new_hub = vec![0.0; n];
        for _ in 0..max_iter {
            // authority: weighted sum of hub scores pointing in; hub: of
            // authority scores pointed to
            pull(&inn, &hub, &mut new_auth);
            pull(&out, &auth, &mut new_hub);
            normalize(&mut new_auth);
            normalize(&mut new_hub);

            let auth_diff: f64 = new_auth.iter().zip(&auth).map(|(a, b)| (a - b).abs()).sum();
            let hub_diff: f64 = new_hub.iter().zip(&hub).map(|(a, b)| (a - b).abs()).sum();
            std::mem::swap(&mut auth, &mut new_auth);
            std::mem::swap(&mut hub, &mut new_hub);
            if auth_diff < tol && hub_diff < tol {
                break;
            }
        }

        let to_map = |x: &[f64]| ids.iter().copied().zip(x.iter().copied()).collect();
        Ok((to_map(&auth), to_map(&hub)))
    }

    /// Walktrap partition of one connected component, as community indices
    /// (0, 1, ...) aligned with `node_ids`, numbered by first appearance.
    ///
    /// Follows Pons and Latapy (2005): every node gets a self-loop, each community
    /// is described by the mean distribution of `steps`-step walks started from its
    /// members, and the pair of adjacent communities whose merger least increases
    /// the mean squared walk distance (`Δσ`) is merged until one is left. The cut
    /// with the highest modularity (for the whole graph, with `two_m` the sum of
    /// all degrees) is returned.
    fn walktrap_component(&self, node_ids: &[u64], steps: usize, two_m: f64) -> Vec<usize> {
        use rayon::prelude::*;
        let n = node_ids.len();
        if n == 1 || two_m == 0.0 {
            return (0..n).collect();
        }
        let mut node_to_idx = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (idx, &node_id) in node_ids.iter().enumerate() {
            node_to_idx.insert(node_id, idx);
        }

        // Edge multiplicities between distinct nodes; self-loops are ignored
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (i, &node_id) in node_ids.iter().enumerate() {
            let mut counts: FxHashMap<usize, f64> = FxHashMap::default();
            for neighbor in self.adjacency_list.get(&node_id).into_iter().flatten() {
                if let Some(&j) = node_to_idx.get(neighbor) {
                    if j != i {
                        *counts.entry(j).or_insert(0.0) += 1.0;
                    }
                }
            }
            let mut row: Vec<(usize, f64)> = counts.into_iter().collect();
            row.sort_unstable_by_key(|&(j, _)| j);
            adj[i] = row;
        }
        let degree: Vec<f64> = adj
            .iter()
            .map(|row| row.iter().map(|&(_, w)| w).sum())
            .collect();
        // Walk degrees include the added self-loop
        let walk_degree: Vec<f64> = degree.iter().map(|&d| d + 1.0).collect();

        // Walk distributions are kept sparse, as `(node, probability)` pairs in node order: a
        // few steps reach only a small part of a large graph. Every sum below adds the same
        // nonzero terms in the same order as it would over dense vectors, so the results are
        // identical to those. Each list ends with `END`.
        type Sparse = Vec<(u32, f64)>;
        const END: (u32, f64) = (u32::MAX, 0.0);

        /// `f(k, x, y)` for each node k in either distribution, in node order, with x and y
        /// its probabilities in `a` and `b` (0 where it's absent)
        fn for_each_union(a: &[(u32, f64)], b: &[(u32, f64)], mut f: impl FnMut(u32, f64, f64)) {
            let (mut i, mut j) = (0, 0);
            loop {
                let ((ka, x), (kb, y)) = (a[i], b[j]);
                if ka == kb {
                    if ka == END.0 {
                        break;
                    }
                    f(ka, x, y);
                    i += 1;
                    j += 1;
                } else if ka < kb {
                    f(ka, x, 0.0);
                    i += 1;
                } else {
                    f(kb, 0.0, y);
                    j += 1;
                }
            }
        }

        // Entry i holds the distribution of a `steps`-step walk started at node i
        let mut vectors: Vec<Sparse> = Vec::with_capacity(2 * n - 1);
        vectors.par_extend((0..n).into_par_iter().map_init(
            || (vec![0.0; n], Vec::new()),
            |(next, touched), i| {
                let mut current: Sparse = vec![(i as u32, 1.0)];
                for _ in 0..steps {
                    for &(k, p) in &current {
                        let k = k as usize;
                        let share = p / walk_degree[k];
                        for (j, add) in std::iter::once((k, share))
                            .chain(adj[k].iter().map(|&(j, w)| (j, share * w)))
                        {
                            if next[j] == 0.0 {
                                touched.push(j as u32);
                            }
                            next[j] += add;
                        }
                    }
                    touched.sort_unstable();
                    current.clear();
                    for &j in touched.iter() {
                        current.push((j, std::mem::take(&mut next[j as usize])));
                    }
                    touched.clear();
                }
                current.push(END);
                current
            },
        ));

        let n_f = n as f64;
        let delta_sigma = |a: &Sparse, b: &Sparse, size_a: f64, size_b: f64| -> f64 {
            let mut r2 = 0.0;
            for_each_union(a, b, |k, x, y| {
                r2 += (x - y) * (x - y) / walk_degree[k as usize]
            });
            size_a * size_b / (size_a + size_b) * r2 / n_f
        };

        // Community state, indexed 0..n for single nodes and n.. for merges
        let mut sizes: Vec<f64> = vec![1.0; n];
        let mut total_degree: Vec<f64> = degree.clone();
        let mut links: Vec<FxHashMap<usize, f64>> = adj
            .iter()
            .map(|row| row.iter().copied().collect())
            .collect();
        // The Δσ of each pair of adjacent communities, and the pairs ordered by Δσ (as bits,
        // which order like the values since none is negative)
        let mut pair_delta: FxHashMap<(usize, usize), f64> = FxHashMap::default();
        let mut by_delta: std::collections::BTreeSet<(u64, usize, usize)> =
            std::collections::BTreeSet::new();
        let initial: Vec<(usize, usize, f64)> = adj
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, row)| {
                let vectors = &vectors;
                let delta_sigma = &delta_sigma;
                row.iter()
                    .filter(move |&&(j, _)| i < j)
                    .map(move |&(j, _)| (i, j, delta_sigma(&vectors[i], &vectors[j], 1.0, 1.0)))
            })
            .collect();
        for (i, j, d) in initial {
            pair_delta.insert((i, j), d);
            by_delta.insert((d.to_bits(), i, j));
        }
        let remove_pair = |pair_delta: &mut FxHashMap<(usize, usize), f64>,
                           by_delta: &mut std::collections::BTreeSet<(u64, usize, usize)>,
                           a: usize,
                           b: usize| {
            if let Some(d) = pair_delta.remove(&(a, b)) {
                by_delta.remove(&(d.to_bits(), a, b));
            }
        };

        let mut modularity: f64 = -degree.iter().map(|d| (d / two_m).powi(2)).sum::<f64>();
        let mut best_modularity = modularity;
        let mut best_merges = 0;
        let mut merges: Vec<(usize, usize)> = Vec::with_capacity(n - 1);

        while let Some(&(min_bits, _, _)) = by_delta.first() {
            // The smallest Δσ, with near-ties going to the pair with the smallest IDs
            let min = f64::from_bits(min_bits);
            let tolerance = min.abs() * 1e-10;
            let (a, b) = by_delta
                .iter()
                .take_while(|&&(bits, _, _)| f64::from_bits(bits) <= min + tolerance)
                .map(|&(_, a, b)| (a, b))
                .min()
                .unwrap();

            let c = sizes.len();
            let between = links[a].get(&b).copied().unwrap_or(0.0);
            modularity +=
                2.0 * between / two_m - 2.0 * total_degree[a] * total_degree[b] / (two_m * two_m);
            merges.push((a, b));
            // On a tie, prefer the cut with fewer communities, as igraph does
            if modularity >= best_modularity - 1e-12 {
                best_modularity = modularity;
                best_merges = merges.len();
            }

            let (size_a, size_b) = (sizes[a], sizes[b]);
            let (va, vb) = (
                std::mem::take(&mut vectors[a]),
                std::mem::take(&mut vectors[b]),
            );
            let mut merged: Sparse = Vec::with_capacity(va.len().max(vb.len()));
            for_each_union(&va, &vb, |k, x, y| {
                merged.push((k, (size_a * x + size_b * y) / (size_a + size_b)))
            });
            merged.push(END);
            vectors.push(merged);
            sizes.push(size_a + size_b);
            total_degree.push(total_degree[a] + total_degree[b]);

            let mut merged_links: FxHashMap<usize, f64> = FxHashMap::default();
            for old in [a, b] {
                for (other, w) in std::mem::take(&mut links[old]) {
                    if other == a || other == b {
                        continue;
                    }
                    *merged_links.entry(other).or_insert(0.0) += w;
                    links[other].remove(&old);
                    remove_pair(
                        &mut pair_delta,
                        &mut by_delta,
                        old.min(other),
                        old.max(other),
                    );
                }
            }
            remove_pair(&mut pair_delta, &mut by_delta, a, b);
            // Late merges compare large distributions, so they're worth spreading over threads
            let neighbors: Vec<usize> = merged_links.keys().copied().collect();
            let work: usize = neighbors
                .iter()
                .map(|&other| vectors[other].len() + vectors[c].len())
                .sum();
            let delta_with_c =
                |&other: &usize| delta_sigma(&vectors[other], &vectors[c], sizes[other], sizes[c]);
            let deltas: Vec<f64> = if work > 1 << 17 {
                neighbors.par_iter().map(delta_with_c).collect()
            } else {
                neighbors.iter().map(delta_with_c).collect()
            };
            for (&other, d) in neighbors.iter().zip(deltas) {
                links[other].insert(c, merged_links[&other]);
                pair_delta.insert((other, c), d);
                by_delta.insert((d.to_bits(), other, c));
            }
            links.push(merged_links);
        }

        // Replay the merges up to the best cut
        let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        for &(a, b) in &merges[..best_merges] {
            let mut joined = std::mem::take(&mut members[a]);
            joined.extend(std::mem::take(&mut members[b]));
            members.push(joined);
        }
        let mut partition = vec![usize::MAX; n];
        let mut groups: Vec<&Vec<usize>> = members.iter().filter(|m| !m.is_empty()).collect();
        groups.sort_unstable_by_key(|m| m.iter().copied().min());
        for (community, group) in groups.into_iter().enumerate() {
            for &i in group {
                partition[i] = community;
            }
        }
        partition
    }
}

// ========== Spectral Utilities ==========

/// Validate `which` and resolve how many eigenvalues to return
fn spectral_count(which: &str, k: Option<usize>, n: usize) -> PyResult<usize> {
    match which {
        "all" => Ok(n),
        "largest" | "smallest" => Ok(k.unwrap_or(6).min(n)),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid 'which' parameter: '{}'. Use 'all', 'largest', or 'smallest'",
            which
        ))),
    }
}

/// Pick the requested eigenvalues from a fully sorted list, keeping its order
///
/// `descending` describes the sort order of `items`, which determines whether the
/// largest values sit at the front or the back.
fn spectral_select<T>(mut items: Vec<T>, which: &str, count: usize, descending: bool) -> Vec<T> {
    let take_front = match which {
        "all" => return items,
        "largest" => descending,
        _ => !descending,
    };
    let count = count.min(items.len());
    if take_front {
        items.truncate(count);
        items
    } else {
        let start = items.len() - count;
        items.split_off(start)
    }
}

/// Laplacian `L = D - A` (or `D^(-1/2) L D^(-1/2)`), with `D` the row sums of `A`
///
/// Isolated nodes get a zero row and column in the normalized variant.
pub(crate) fn spectral_laplacian(adj: &CsrMatrix, normalized: bool) -> CsrMatrix {
    let n = adj.n();
    let degrees = adj.row_sums();
    let scale: Vec<f64> = if normalized {
        degrees
            .iter()
            .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
            .collect()
    } else {
        vec![1.0; n]
    };

    let mut triplets = Vec::new();
    for i in 0..n {
        for (j, v) in adj.row(i) {
            if j != i {
                triplets.push((i, j, -v * scale[i] * scale[j]));
            }
        }
        triplets.push((i, i, (degrees[i] - adj.diagonal(i)) * scale[i] * scale[i]));
    }
    CsrMatrix::from_triplets(n, triplets)
}

/// Smallest graph size for which `"largest"`/`"smallest"` use the sparse solver
const SPARSE_SPECTRUM_MIN_NODES: usize = 400;

/// Largest graph size for which a failed sparse solve falls back to the dense solver
const DENSE_SPECTRUM_FALLBACK_MAX_NODES: usize = 3000;

/// Flip an eigenvector so its first non-negligible entry is positive
pub(crate) fn normalize_eigenvector_sign(vector: &mut [f64]) {
    if let Some(&first) = vector.iter().find(|v| v.abs() > 1e-12) {
        if first < 0.0 {
            vector.iter_mut().for_each(|v| *v = -*v);
        }
    }
}

/// (eigenpairs as (value, vector), first two eigenvalues of the full spectrum)
pub(crate) type SpectralPairs = (Vec<(f64, Vec<f64>)>, Vec<f64>);

/// The largest eigenvalue of a symmetric matrix and a unit eigenvector for it (None if the
/// matrix is empty). Uses the sparse solver on large matrices and the dense one otherwise,
/// or when a sparse solve on a moderately sized matrix fails to converge
pub(crate) fn leading_eigenpair<M: SymmetricOperator>(
    matrix: &M,
) -> PyResult<Option<(f64, Vec<f64>)>> {
    use crate::algorithms::sparse_eigen::{
        block_size, iteration_budget, symmetric_extremal_eigenpairs, Extremal, SubspaceOptions,
    };

    let n = matrix.n();
    let mut options = SubspaceOptions::default();
    if n >= SPARSE_SPECTRUM_MIN_NODES && block_size(1, &options) * 8 <= n {
        if n <= DENSE_SPECTRUM_FALLBACK_MAX_NODES {
            options.max_iter = iteration_budget(matrix, 1, &options);
        }
        if let Some(pairs) = symmetric_extremal_eigenpairs(matrix, 1, Extremal::Largest, &options) {
            return Ok(pairs.into_iter().next());
        }
        if n > DENSE_SPECTRUM_FALLBACK_MAX_NODES {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Sparse eigenvalue computation failed to converge",
            ));
        }
    }
    if n == 0 {
        return Ok(None);
    }
    let eigen = crate::algorithms::eigen::symmetric_eigen(matrix.to_dense());
    let lead = (0..n).fold(0, |best, j| {
        if eigen.eigenvalues[j] > eigen.eigenvalues[best] {
            j
        } else {
            best
        }
    });
    let vector = eigen.eigenvectors.column(lead).iter().copied().collect();
    Ok(Some((eigen.eigenvalues[lead], vector)))
}

/// Selected eigenpairs of a symmetric matrix plus its two leading eigenvalues
///
/// Pairs are in output order (`descending` or ascending by eigenvalue). The second
/// return value holds the first two eigenvalues of the *full* sorted spectrum (the
/// two largest if `descending`, else the two smallest), for spectral gap and
/// algebraic connectivity. Large sparse problems asking for a few extremal
/// eigenvalues use Chebyshev-filtered subspace iteration; everything else, and any
/// sparse solve that fails to converge on a moderately sized matrix, uses the dense
/// symmetric solver.
pub(crate) fn spectral_symmetric<M: SymmetricOperator>(
    matrix: &M,
    which: &str,
    count: usize,
    descending: bool,
) -> PyResult<SpectralPairs> {
    use crate::algorithms::sparse_eigen::{
        block_size, iteration_budget, symmetric_extremal_eigenpairs, Extremal, SubspaceOptions,
    };

    let n = matrix.n();
    let wanted = match which {
        "largest" => Some(Extremal::Largest),
        "smallest" => Some(Extremal::Smallest),
        _ => None,
    };
    let mut options = SubspaceOptions::default();
    let sparse_ok = |k: usize| n >= SPARSE_SPECTRUM_MIN_NODES && block_size(k, &options) * 8 <= n;

    if let Some(end) = wanted.filter(|_| sparse_ok(count.max(2))) {
        // With a dense fallback available, don't let a slow sparse solve cost more
        if n <= DENSE_SPECTRUM_FALLBACK_MAX_NODES {
            options.max_iter = iteration_budget(matrix, count.max(2), &options);
        }
        let leading_end = if descending {
            Extremal::Largest
        } else {
            Extremal::Smallest
        };
        let solve = |k: usize, end: Extremal| {
            symmetric_extremal_eigenpairs(matrix, k.min(n), end, &options)
        };

        let main = solve(
            if end == leading_end {
                count.max(2)
            } else {
                count
            },
            end,
        );
        let leading: Option<Vec<f64>> = match &main {
            Some(pairs) if end == leading_end => Some(pairs.iter().take(2).map(|p| p.0).collect()),
            Some(_) => solve(2, leading_end).map(|p| p.into_iter().map(|p| p.0).collect()),
            None => None,
        };

        if let (Some(mut pairs), Some(leading)) = (main, leading) {
            pairs.truncate(count);
            // Solver output runs from the wanted end inwards
            if (end == Extremal::Largest) != descending {
                pairs.reverse();
            }
            pairs
                .iter_mut()
                .for_each(|(_, v)| normalize_eigenvector_sign(v));
            return Ok((pairs, leading));
        }

        if n > DENSE_SPECTRUM_FALLBACK_MAX_NODES {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Sparse eigenvalue computation failed to converge",
            ));
        }
    }

    let eigen = crate::algorithms::eigen::symmetric_eigen(matrix.to_dense());
    let mut pairs: Vec<(f64, Vec<f64>)> = eigen
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(idx, &value)| {
            let mut vector: Vec<f64> = eigen.eigenvectors.column(idx).iter().copied().collect();
            normalize_eigenvector_sign(&mut vector);
            (value, vector)
        })
        .collect();

    if descending {
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    } else {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let leading = pairs.iter().take(2).map(|p| p.0).collect();
    Ok((spectral_select(pairs, which, count, descending), leading))
}

/// Eigenvalues of a general (non-symmetric) real matrix
fn spectral_complex_eigenvalues(matrix: na::DMatrix<f64>) -> PyResult<Vec<na::Complex<f64>>> {
    crate::algorithms::eigen::general_eigenvalues(&matrix).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "Eigenvalue computation failed to converge for directed graph",
        )
    })
}

/// Convert complex eigenvalues into a list of Python `complex` objects
fn spectral_complex_list<'py>(
    py: Python<'py>,
    values: &[na::Complex<f64>],
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(
        py,
        values
            .iter()
            .map(|c| pyo3::types::PyComplex::from_doubles(py, c.re, c.im)),
    )
}

// ============================================================================
// Test-support helpers (compiled only for `cargo test`)
// ============================================================================

/// Small, panicking convenience wrappers around `add_node_rust` / `add_edge_rust`
/// for use in Rust unit tests across the crate.
#[cfg(test)]
impl Graph {
    /// Add a node with the given label (id auto-assigned); returns the new node id.
    pub(crate) fn add_test_node(&mut self, label: impl Into<String>) -> u64 {
        self.add_node_rust(Node {
            id: 0,
            label: Some(label.into()),
            attributes: None,
            types: 0,
            time: None,
        })
        .expect("add_test_node failed")
    }

    /// Add an unlabeled node with an explicit id (must be >= 1; id 0 means auto-assign).
    pub(crate) fn add_test_node_with_id(&mut self, id: u64) -> u64 {
        assert!(id != 0, "node id 0 is reserved for auto-assignment");
        self.add_node_rust(Node {
            id,
            label: None,
            attributes: None,
            types: 0,
            time: None,
        })
        .expect("add_test_node_with_id failed")
    }

    /// Add an edge between two node ids; returns the new edge id.
    pub(crate) fn add_test_edge(&mut self, source: u64, target: u64, weight: Option<f64>) -> u64 {
        self.add_edge_rust(Edge {
            id: 0,
            source,
            target,
            weight,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .expect("add_test_edge failed")
    }

    /// Add an edge between two nodes identified by label; returns the new edge id.
    pub(crate) fn add_test_edge_by_label(
        &mut self,
        source: &str,
        target: &str,
        weight: Option<f64>,
    ) -> u64 {
        let s = self.id_from_label(source).expect("unknown source label");
        let t = self.id_from_label(target).expect("unknown target label");
        self.add_test_edge(s, t, weight)
    }

    /// Add a path of `n` unlabeled nodes; returns the node ids in path order.
    pub(crate) fn add_test_path(&mut self, n: usize) -> Vec<u64> {
        let ids: Vec<u64> = (0..n).map(|_| self.add_test_unlabeled_node()).collect();
        for w in ids.windows(2) {
            self.add_test_edge(w[0], w[1], None);
        }
        ids
    }

    /// Add a cycle of `n` unlabeled nodes; returns the node ids in cycle order.
    pub(crate) fn add_test_cycle(&mut self, n: usize) -> Vec<u64> {
        let ids = self.add_test_path(n);
        if n > 2 {
            self.add_test_edge(ids[n - 1], ids[0], None);
        }
        ids
    }

    /// Add a star of `n` unlabeled nodes in total (hub plus `n - 1` leaves);
    /// returns the node ids with the hub first.
    pub(crate) fn add_test_star(&mut self, n: usize) -> Vec<u64> {
        let ids: Vec<u64> = (0..n).map(|_| self.add_test_unlabeled_node()).collect();
        for &leaf in ids.iter().skip(1) {
            self.add_test_edge(ids[0], leaf, None);
        }
        ids
    }

    fn add_test_unlabeled_node(&mut self) -> u64 {
        self.add_node_rust(Node {
            id: 0,
            label: None,
            attributes: None,
            types: 0,
            time: None,
        })
        .expect("add_test_unlabeled_node failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pair_indices_cover_every_pair_once() {
        for n in [2, 3, 7, 50] {
            let undirected: Vec<_> = (0..n * (n - 1) / 2)
                .map(|k| undirected_pair(n, k))
                .collect();
            let expected: Vec<_> = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .collect();
            assert_eq!(undirected, expected);

            let directed: Vec<_> = (0..n * (n - 1)).map(|k| directed_pair(n, k)).collect();
            let expected: Vec<_> = (0..n)
                .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
                .collect();
            assert_eq!(directed, expected);
        }
        // the last pairs of a large graph, where the floating-point row estimate is tightest
        let n = 3_000_000;
        let total = n * (n - 1) / 2;
        assert_eq!(undirected_pair(n, total - 1), (n - 2, n - 1));
        assert_eq!(undirected_pair(n, total - 2), (n - 3, n - 1));
        assert_eq!(undirected_pair(n, total - 3), (n - 3, n - 2));
        assert_eq!(undirected_pair(n, n - 1), (1, 2));
    }

    #[test]
    fn test_sample_indices_are_distinct_and_in_range() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        for (total, amount) in [(10, 0), (10, 3), (10, 5), (10, 6), (10, 10), (1000, 999)] {
            let picked = sample_indices(&mut rng, total, amount);
            assert_eq!(picked.len(), amount);
            assert!(picked.iter().all(|&k| k < total));
            let distinct: FxHashSet<usize> = picked.iter().copied().collect();
            assert_eq!(distinct.len(), amount);
        }
    }

    #[test]
    fn test_create_empty_graph() {
        let graph = Graph::new_rust(false, false);
        assert_eq!(graph.num_nodes(), 0);
        assert_eq!(graph.num_edges(), 0);
        assert!(!graph.is_directed());
    }

    #[test]
    fn test_add_nodes() {
        let mut graph = Graph::new_rust(false, false);
        // id 0 = auto-assign
        let node1 = Node::new(0, Some("A".to_string()), None);
        let node2 = Node::new(0, Some("B".to_string()), None);

        assert!(graph.add_node(node1).is_ok());
        assert!(graph.add_node(node2).is_ok());
        assert_eq!(graph.num_nodes(), 2);
    }

    #[test]
    fn test_add_edges() {
        let mut graph = Graph::new_rust(false, false);

        // Add nodes first
        let a = graph.add_test_node("A");
        let b = graph.add_test_node("B");

        // Add edge (ID will be auto-assigned)
        let edge = Edge::new(0, a, b, Some(1.0), None);
        assert!(graph.add_edge(edge).is_ok());
        assert_eq!(graph.num_edges(), 1);

        // Check edge ID was auto-assigned
        let edge_ids = graph.edge_ids();
        assert_eq!(edge_ids.len(), 1);
        assert_eq!(edge_ids[0], 1);
    }

    #[test]
    fn test_neighbors() {
        let mut graph = Graph::new_rust(false, false);

        let a = graph.add_test_node("A");
        let b = graph.add_test_node("B");
        let c = graph.add_test_node("C");

        graph.add_test_edge_by_label("A", "B", None);
        graph.add_test_edge_by_label("A", "C", None);

        let neighbors = graph.neighbors(a).unwrap();
        assert_eq!(neighbors.len(), 2);
        assert!(neighbors.contains(&b));
        assert!(neighbors.contains(&c));
    }

    #[test]
    fn test_directed_graph() {
        let mut graph = Graph::new_rust(true, false);

        let a = graph.add_test_node("A");
        let b = graph.add_test_node("B");

        graph.add_test_edge_by_label("A", "B", None);

        // In directed graph, B should not have A as neighbor
        let b_neighbors = graph.neighbors(b).unwrap();
        assert_eq!(b_neighbors.len(), 0);

        let a_neighbors = graph.neighbors(a).unwrap();
        assert_eq!(a_neighbors.len(), 1);
    }
}

/// A (key, node) pair in AdaStar's OPEN heap, ordered by key (k1, then k2) and then by node
/// ID so ties resolve deterministically. Keys are compared with `total_cmp`.
#[derive(Clone, Copy, PartialEq)]
struct OpenEntry {
    key: (f64, f64),
    node: u64,
}

impl Eq for OpenEntry {}

impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key
            .0
            .total_cmp(&other.key.0)
            .then(self.key.1.total_cmp(&other.key.1))
            .then(self.node.cmp(&other.node))
    }
}

/// Anytime Dynamic A* (ADA*) path planner
///
/// A stateful search algorithm that can:
/// - Return suboptimal paths quickly (anytime property)
/// - Iteratively improve paths with lower epsilon (anytime refinement)
/// - Handle dynamic graph changes efficiently (reuses computation)
///
/// Based on: Likhachev et al. "Anytime dynamic A*" ICAPS 2005
#[pyclass]
pub struct AdaStar {
    graph_id: Option<usize>, // Track which graph this search is for
    source: u64,
    target: u64,
    weight_attr: Option<String>,
    epsilon: f64,

    // g-values: estimate of cost from state to goal
    state_to_goal_est: FxHashMap<u64, f64>,

    // rhs-values: one-step lookahead cost
    one_step_lookahead: FxHashMap<u64, f64>,

    // Priority queue sets
    open: FxHashMap<u64, (f64, f64)>, // node -> (k1, k2) key
    // Min-heap mirror of `open` for O(log n) minimum lookup. Entries are never removed
    // eagerly: an entry is stale once its node left `open` or got a different key, and stale
    // entries are skipped when they reach the top (see `peek_min_open`)
    open_heap: std::collections::BinaryHeap<std::cmp::Reverse<OpenEntry>>,
    closed: FxHashSet<u64>,
    incons: FxHashSet<u64>,

    visited: FxHashSet<u64>,
    initialize: bool,

    // Store heuristic as Python callback
    heuristic: Option<PyObject>,
}

#[pymethods]
impl AdaStar {
    #[new]
    #[pyo3(signature = (source, target, weight_attr=None, initial_epsilon=1000.0, heuristic=None))]
    fn new(
        source: u64,
        target: u64,
        weight_attr: Option<String>,
        initial_epsilon: f64,
        heuristic: Option<PyObject>,
    ) -> Self {
        AdaStar {
            graph_id: None,
            source,
            target,
            weight_attr,
            epsilon: initial_epsilon,
            state_to_goal_est: FxHashMap::default(),
            one_step_lookahead: FxHashMap::default(),
            open: FxHashMap::default(),
            open_heap: std::collections::BinaryHeap::new(),
            closed: FxHashSet::default(),
            incons: FxHashSet::default(),
            visited: FxHashSet::default(),
            initialize: true,
            heuristic,
        }
    }

    /// Initialize the search with a graph
    fn initialize_search(&mut self, graph: &Graph) {
        self.graph_id = Some(graph as *const _ as usize);

        // Preallocate HashMaps with graph size
        let n = graph.nodes.len();
        self.state_to_goal_est = FxHashMap::with_capacity_and_hasher(n, Default::default());
        self.one_step_lookahead = FxHashMap::with_capacity_and_hasher(n, Default::default());
        self.open = FxHashMap::with_capacity_and_hasher(n, Default::default());
        self.open_heap.clear();
        self.closed = FxHashSet::with_capacity_and_hasher(n, Default::default());
        self.incons = FxHashSet::with_capacity_and_hasher(n, Default::default());
        self.visited = FxHashSet::with_capacity_and_hasher(n, Default::default());

        // Initialize g and rhs values
        for &node_id in graph.nodes.keys() {
            self.state_to_goal_est.insert(node_id, f64::INFINITY);
            self.one_step_lookahead.insert(node_id, f64::INFINITY);
        }

        // Target has rhs = 0
        self.one_step_lookahead.insert(self.target, 0.0);

        // Add target to OPEN with its key
        let key = self.compute_key(self.target, graph);
        self.open_insert(self.target, key);
    }

    /// Compute or improve the path with given epsilon
    fn compute_or_improve_path(&mut self, py: Python, graph: &Graph, epsilon: f64) -> PyResult<()> {
        // Initialize on first call
        if self.initialize {
            self.initialize_search(graph);
            self.epsilon = epsilon;
            self.initialize = false;
        } else {
            // Move INCONS to OPEN
            self.epsilon = epsilon;
            let incons: Vec<u64> = self.incons.drain().collect();
            for state in incons {
                let key = self.compute_key(state, graph);
                self.open_insert(state, key);
            }

            // Update all OPEN keys
            let n = self.open.len();
            let mut open_nodes = Vec::with_capacity(n);
            open_nodes.extend(self.open.keys().copied());
            for node in open_nodes {
                let key = self.compute_key(node, graph);
                self.open_insert(node, key);
            }

            self.closed.clear();
        }

        // Main search loop
        loop {
            // Get minimum key from OPEN
            let (min_node, min_key) = match self.peek_min_open() {
                Some((node, key)) => (Some(node), key),
                None => (None, (f64::INFINITY, f64::INFINITY)),
            };

            // Termination condition
            let source_key = self.compute_key(self.source, graph);
            let source_g = self
                .state_to_goal_est
                .get(&self.source)
                .copied()
                .unwrap_or(f64::INFINITY);
            let source_rhs = self
                .one_step_lookahead
                .get(&self.source)
                .copied()
                .unwrap_or(f64::INFINITY);

            if min_key >= source_key && source_g == source_rhs {
                break;
            }

            if let Some(u) = min_node {
                self.open.remove(&u);
                self.visited.insert(u);

                let g_u = self
                    .state_to_goal_est
                    .get(&u)
                    .copied()
                    .unwrap_or(f64::INFINITY);
                let rhs_u = self
                    .one_step_lookahead
                    .get(&u)
                    .copied()
                    .unwrap_or(f64::INFINITY);

                if g_u > rhs_u {
                    // Overconsistent: make consistent
                    self.state_to_goal_est.insert(u, rhs_u);
                    self.closed.insert(u);

                    // Update predecessors
                    for pred in Self::predecessors_of(u, graph) {
                        self.update_state(py, pred, graph)?;
                    }
                } else {
                    // Underconsistent: set g to infinity and update
                    self.state_to_goal_est.insert(u, f64::INFINITY);

                    // Update u and its predecessors
                    self.update_state(py, u, graph)?;
                    for pred in Self::predecessors_of(u, graph) {
                        self.update_state(py, pred, graph)?;
                    }
                }
            } else {
                break;
            }
        }

        Ok(())
    }

    /// Update graph with edge weight changes
    fn update_graph(
        &mut self,
        py: Python,
        graph: &Graph,
        changes: Vec<(u64, u64, f64)>,
    ) -> PyResult<()> {
        // Apply changes to graph (caller must do this)
        // Just update affected states

        for (u, v, _new_weight) in changes {
            self.update_state(py, u, graph)?;
            self.update_state(py, v, graph)?;
        }

        // Move INCONS to OPEN
        let incons: Vec<u64> = self.incons.drain().collect();
        for state in incons {
            let key = self.compute_key(state, graph);
            self.open_insert(state, key);
        }

        // Update all OPEN keys
        let n = self.open.len();
        let mut open_nodes = Vec::with_capacity(n);
        open_nodes.extend(self.open.keys().copied());
        for node in open_nodes {
            let key = self.compute_key(node, graph);
            self.open_insert(node, key);
        }

        self.closed.clear();

        Ok(())
    }

    /// Extract current path from source to target
    fn extract_path(&self, graph: &Graph) -> PyResult<Vec<u64>> {
        // Check if source is reachable from target (backward search direction)
        let source_g = self
            .state_to_goal_est
            .get(&self.source)
            .copied()
            .unwrap_or(f64::INFINITY);
        if source_g.is_infinite() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "No path exists from {} to {}",
                self.source, self.target
            )));
        }

        // Preallocate path with reasonable capacity (won't exceed n)
        let mut path = Vec::with_capacity(graph.nodes.len());
        path.push(self.source);
        let mut current = self.source;

        // Follow greedy policy: pick successor that minimizes cost(current,succ) + g(succ)
        // This reconstructs the optimal path found by the backward search
        while current != self.target {
            let neighbors = graph.adjacency_list.get(&current).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "No path exists: node {} has no neighbors",
                    current
                ))
            })?;

            // Find neighbor that minimizes edge_cost + g_value
            let next = neighbors
                .iter()
                .min_by(|&&a, &&b| {
                    let g_a = self
                        .state_to_goal_est
                        .get(&a)
                        .copied()
                        .unwrap_or(f64::INFINITY);
                    let g_b = self
                        .state_to_goal_est
                        .get(&b)
                        .copied()
                        .unwrap_or(f64::INFINITY);
                    let cost_a = self.get_edge_weight(current, a, graph) + g_a;
                    let cost_b = self.get_edge_weight(current, b, graph) + g_b;
                    cost_a
                        .partial_cmp(&cost_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .copied()
                .ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                        "No path exists from {} to {}",
                        self.source, self.target
                    ))
                })?;

            if path.len() > graph.nodes.len() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "Path contains cycle or is too long",
                ));
            }

            path.push(next);
            current = next;
        }

        Ok(path)
    }
}

impl AdaStar {
    /// Update the state (rhs value) of a node
    fn update_state(&mut self, _py: Python, n: u64, graph: &Graph) -> PyResult<()> {
        if n != self.target {
            // Compute rhs(n) = min over successors of (g(s') + c(n, s'))
            let mut min_rhs = f64::INFINITY;

            if let Some(neighbors) = graph.adjacency_list.get(&n) {
                for &succ in neighbors {
                    let g_succ = self
                        .state_to_goal_est
                        .get(&succ)
                        .copied()
                        .unwrap_or(f64::INFINITY);
                    let edge_cost = self.get_edge_weight(n, succ, graph);
                    let rhs_candidate = g_succ + edge_cost;

                    if rhs_candidate < min_rhs {
                        min_rhs = rhs_candidate;
                    }
                }
            }

            self.one_step_lookahead.insert(n, min_rhs);
        }

        // Remove from OPEN if present
        self.open.remove(&n);

        // Update OPEN/INCONS based on consistency
        let g_n = self
            .state_to_goal_est
            .get(&n)
            .copied()
            .unwrap_or(f64::INFINITY);
        let rhs_n = self
            .one_step_lookahead
            .get(&n)
            .copied()
            .unwrap_or(f64::INFINITY);

        if g_n != rhs_n {
            if !self.closed.contains(&n) {
                let key = self.compute_key(n, graph);
                self.open_insert(n, key);
            } else {
                self.incons.insert(n);
            }
        }

        Ok(())
    }

    /// Nodes with an edge into `u`, from the graph's edge index. This used to scan every
    /// node's adjacency list on each expansion, which made the search O(V²) on its own.
    fn predecessors_of(u: u64, graph: &Graph) -> Vec<u64> {
        graph
            .edge_index()
            .predecessors
            .get(&u)
            .cloned()
            .unwrap_or_default()
    }

    /// Insert or re-key a node in OPEN, mirroring it into the heap
    fn open_insert(&mut self, node: u64, key: (f64, f64)) {
        self.open.insert(node, key);
        self.open_heap
            .push(std::cmp::Reverse(OpenEntry { key, node }));
        // Bulk re-keying (new epsilon, graph updates) leaves stale entries behind; rebuild
        // from `open` before they outnumber the live ones too much
        if self.open_heap.len() > 4 * self.open.len() + 64 {
            self.open_heap = self
                .open
                .iter()
                .map(|(&node, &key)| std::cmp::Reverse(OpenEntry { key, node }))
                .collect();
        }
    }

    /// The OPEN node with the smallest key (ties broken by smallest node ID), without
    /// removing it. This used to scan all of OPEN on every expansion.
    fn peek_min_open(&mut self) -> Option<(u64, (f64, f64))> {
        while let Some(std::cmp::Reverse(top)) = self.open_heap.peek() {
            match self.open.get(&top.node) {
                Some(&key) if key == top.key => return Some((top.node, key)),
                _ => {
                    self.open_heap.pop(); // stale: removed from OPEN or re-keyed
                }
            }
        }
        None
    }

    /// Compute priority key for a node
    #[inline]
    fn compute_key(&self, n: u64, _graph: &Graph) -> (f64, f64) {
        let g_n = self
            .state_to_goal_est
            .get(&n)
            .copied()
            .unwrap_or(f64::INFINITY);
        let rhs_n = self
            .one_step_lookahead
            .get(&n)
            .copied()
            .unwrap_or(f64::INFINITY);

        // Heuristic estimates distance from n to source (backward search direction)
        let h = self.get_heuristic(n, self.source);

        // ARA*/ADA* key: (min(g,rhs) + epsilon*h, min(g,rhs))
        let min_val = if g_n < rhs_n { g_n } else { rhs_n };
        (min_val + self.epsilon * h, min_val)
    }

    /// Get heuristic value
    #[inline]
    fn get_heuristic(&self, from: u64, to: u64) -> f64 {
        if let Some(ref heuristic_fn) = self.heuristic {
            Python::with_gil(|py| match heuristic_fn.call1(py, (from, to)) {
                Ok(result) => result.extract::<f64>(py).unwrap_or(0.0),
                Err(_) => 0.0,
            })
        } else {
            0.0 // Default: Dijkstra-like (no heuristic)
        }
    }

    /// Get edge weight from graph
    #[inline]
    fn get_edge_weight(&self, from: u64, to: u64, graph: &Graph) -> f64 {
        // Cost of stepping from `from` to `to`: the cheapest edge stored as `from -> to` or, on
        // an undirected graph, as `to -> from`. Each edge's weight comes from the `weight_attr`
        // attribute, or the weight field without one, else 1.0. Positions come from the graph's
        // edge index rather than a scan of every edge.
        let index = graph.edge_index();
        let forward = index.positions_by_pair.get(&(from, to));
        let reverse = if graph.directed || from == to {
            None
        } else {
            index.positions_by_pair.get(&(to, from))
        };

        let mut best = f64::INFINITY; // stays infinite if no edge exists
        for &position in forward.into_iter().chain(reverse).flatten() {
            best = best.min(self.resolve_edge_weight(&graph.edges[position]));
        }
        best
    }

    /// An edge's weight for AdaStar: the `weight_attr` attribute (`"weight"` falling back to the
    /// weight field), or the weight field without one, else 1.0
    fn resolve_edge_weight(&self, edge: &Edge) -> f64 {
        match self.weight_attr.as_deref() {
            None => edge.weight.unwrap_or(1.0),
            Some(name) => Python::with_gil(|py| {
                crate::utils::named_edge_weight(py, edge, name).unwrap_or(1.0)
            }),
        }
    }
}

// ============================================================================
// Matrix Operations for Walk Counting
// ============================================================================

/// The n × n row-major product of two n × n row-major matrices, saturating at u64::MAX
fn multiply_matrices(a: &[u64], b: &[u64], n: usize) -> Vec<u64> {
    let mut result = vec![0u64; n * n];
    for i in 0..n {
        let out = &mut result[i * n..(i + 1) * n];
        for (k, &a_ik) in a[i * n..(i + 1) * n].iter().enumerate() {
            if a_ik == 0 {
                continue;
            }
            for (o, &b_kj) in out.iter_mut().zip(&b[k * n..(k + 1) * n]) {
                *o = o.saturating_add(a_ik.saturating_mul(b_kj));
            }
        }
    }
    result
}

/// `A^power` for the n × n row-major matrix `A` of edge multiplicities, with every entry
/// saturating at u64::MAX (all entries are non-negative, so an entry saturates exactly when
/// its true value reaches u64::MAX)
///
/// Repeated squaring costs about `log2(power) + popcount(power)` dense products of `O(n³)`.
/// Stepping each row's counts along the nonzero entries instead costs `O(power × (n + nnz))`
/// per row, which is far cheaper on sparse graphs and short walks, so that is used whenever
/// its estimate is lower.
fn walk_counts(adj: &[u64], n: usize, power: usize) -> Vec<u64> {
    if power == 0 {
        let mut identity = vec![0u64; n * n];
        for i in 0..n {
            identity[i * n + i] = 1;
        }
        return identity;
    }
    if power == 1 {
        return adj.to_vec();
    }

    // Out-neighbors of each row with their multiplicities
    let rows: Vec<Vec<(usize, u64)>> = (0..n)
        .map(|i| {
            adj[i * n..(i + 1) * n]
                .iter()
                .enumerate()
                .filter(|(_, &m)| m > 0)
                .map(|(j, &m)| (j, m))
                .collect()
        })
        .collect();
    let nnz: usize = rows.iter().map(Vec::len).sum();

    let products = (usize::BITS - power.leading_zeros() - 1 + power.count_ones() - 1) as f64;
    let dense_cost = products * (n as f64).powi(3);
    let sparse_cost = n as f64 * power as f64 * (n + nnz) as f64;
    if dense_cost < sparse_cost {
        return dense_power(adj, n, power);
    }

    let mut result = vec![0u64; n * n];
    let mut cur = vec![0u64; n];
    let mut next = vec![0u64; n];
    // The nonzero entries of `cur` and `next`, so each step touches only reached nodes
    let mut cur_nodes: Vec<usize> = Vec::with_capacity(n);
    let mut next_nodes: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        cur[i] = 1;
        cur_nodes.push(i);
        for _ in 0..power {
            for &u in &cur_nodes {
                let c = cur[u];
                for &(v, m) in &rows[u] {
                    if next[v] == 0 {
                        next_nodes.push(v);
                    }
                    next[v] = next[v].saturating_add(c.saturating_mul(m));
                }
                cur[u] = 0;
            }
            cur_nodes.clear();
            std::mem::swap(&mut cur, &mut next);
            std::mem::swap(&mut cur_nodes, &mut next_nodes);
            if cur_nodes.is_empty() {
                break;
            }
        }
        let out = &mut result[i * n..(i + 1) * n];
        for &u in &cur_nodes {
            out[u] = cur[u];
            cur[u] = 0;
        }
        cur_nodes.clear();
    }
    result
}

/// `A^power` by repeated squaring, for `power >= 2`
fn dense_power(adj: &[u64], n: usize, power: usize) -> Vec<u64> {
    let mut result: Option<Vec<u64>> = None;
    let mut base = adj.to_vec();
    let mut p = power;
    loop {
        if p & 1 == 1 {
            result = Some(match result {
                None => base.clone(),
                Some(r) => multiply_matrices(&r, &base, n),
            });
        }
        p >>= 1;
        if p == 0 {
            break;
        }
        base = multiply_matrices(&base, &base, n);
    }
    result.expect("power >= 1")
}
