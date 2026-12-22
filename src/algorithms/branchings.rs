//! Trees and branchings: Edmonds' optimum branchings and spanning arborescences, the
//! matrix-tree theorem count of spanning trees, weighted uniform spanning tree sampling
//! (Wilson's algorithm), branching recognition and Prüfer sequences.
//!
//! Edge values come from the edge attribute named by `weight_attr`, else the edge weight
//! (1.0 when unset). An edge without a numeric value under `weight_attr` raises `ValueError`,
//! except that `"weight"` falls back to the weight field, as in `minimum_spanning_tree()`.

use crate::graph::{Edge, Graph, Node};
use crate::utils::Seed;
use itertools::Itertools;
use nalgebra as na;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

fn sorted_ids(graph: &Graph) -> (Vec<u64>, FxHashMap<u64, usize>) {
    let mut ids = graph.get_node_ids();
    ids.sort_unstable();
    let idx = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    (ids, idx)
}

fn value_err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(pyo3::exceptions::PyValueError::new_err(msg.into()))
}

fn edge_value(py: Python, e: &Edge, weight_attr: Option<&str>) -> PyResult<f64> {
    match weight_attr {
        None => Ok(e.weight.unwrap_or(1.0)),
        Some(attr) => crate::utils::require_named_edge_weight(py, e, attr, "weight_attr"),
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// True when the graph's edges (direction ignored) connect all `n` indexed nodes.
fn spans(n: usize, pairs: impl Iterator<Item = (usize, usize)>) -> bool {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut parts = n;
    for (a, b) in pairs {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[ra] = rb;
            parts -= 1;
        }
    }
    parts <= 1
}

// ---------------------------------------------------------------------------------------------
// Edmonds' algorithm
// ---------------------------------------------------------------------------------------------

/// A branching weight ordered lexicographically: first the number `f` of forced (included)
/// edges, then the edge count `k`, then the total `w`. Optimum branchings use `k = 0` (pure
/// weight); spanning arborescences use `k = 1` per edge, so the maximum first takes as many
/// edges as possible (`n - 1` when a spanning arborescence exists) and only then the best
/// weight. Included edges carry `f = 1`, so they are all taken whenever some branching holds
/// them. Karp's contraction only needs an ordered group, so the triple works exactly, without
/// large additive constants.
#[derive(Clone, Copy, Debug)]
pub(crate) struct W {
    pub(crate) f: i64,
    pub(crate) k: i64,
    pub(crate) w: f64,
}

impl W {
    fn cmp(&self, other: &W) -> Ordering {
        self.f
            .cmp(&other.f)
            .then(self.k.cmp(&other.k))
            .then(self.w.partial_cmp(&other.w).unwrap_or(Ordering::Equal))
    }
    fn positive(&self) -> bool {
        self.cmp(&W { f: 0, k: 0, w: 0.0 }) == Ordering::Greater
    }
    fn shift(&self, minus: W, plus: W) -> W {
        W {
            f: self.f - minus.f + plus.f,
            k: self.k - minus.k + plus.k,
            w: self.w - minus.w + plus.w,
        }
    }
}

/// The heaviest positive edge of `list` (edge index and weight), the earliest of equals.
fn heaviest(list: &[(usize, W)]) -> Option<(usize, W)> {
    let mut pick: Option<(usize, W)> = None;
    for &(i, w) in list {
        if !w.positive() {
            continue;
        }
        match pick {
            Some((_, b)) if b.cmp(&w) != Ordering::Less => {}
            _ => pick = Some((i, w)),
        }
    }
    pick
}

/// The root of `x` in a union-find forest kept without path compression, so that unions can
/// be undone.
fn root_of(parent: &[usize], mut x: usize) -> usize {
    while parent[x] != x {
        x = parent[x];
    }
    x
}

/// The in-edges of each node of `max_branching()`: nodes `0..n`, then one per contracted
/// cycle, in order.
trait InEdges {
    /// The heaviest positive in-edge of `node` (edge index and weight) from outside it, the
    /// earliest of equals. `inside` tells whether an edge's source is in the node.
    fn heaviest_in(&mut self, node: usize, inside: &dyn Fn(usize) -> bool) -> Option<(usize, W)>;

    /// Add the node for a cycle: its members' in-edges from outside it, each member given with
    /// the weight of its chosen edge, reweighted against `low`, the lightest of those, as
    /// Karp's contraction does. None where the weights can no longer be kept exactly.
    fn contract(
        &mut self,
        members: &[(usize, W)],
        low: W,
        inside: &dyn Fn(usize) -> bool,
    ) -> Option<()>;
}

/// In-edge lists in edge order, reweighted in full at each contraction.
struct Lists(Vec<Vec<(usize, W)>>);

impl Lists {
    fn new(n: usize, edges: &[(usize, usize, W)]) -> Lists {
        let mut incoming: Vec<Vec<(usize, W)>> = vec![Vec::new(); n];
        for (i, &(u, v, w)) in edges.iter().enumerate() {
            if u != v {
                incoming[v].push((i, w));
            }
        }
        Lists(incoming)
    }
}

impl InEdges for Lists {
    fn heaviest_in(&mut self, node: usize, _: &dyn Fn(usize) -> bool) -> Option<(usize, W)> {
        heaviest(&self.0[node])
    }

    fn contract(
        &mut self,
        members: &[(usize, W)],
        low: W,
        inside: &dyn Fn(usize) -> bool,
    ) -> Option<()> {
        let mut lists = Vec::with_capacity(members.len());
        for &(y, w_y) in members {
            let mut list = std::mem::take(&mut self.0[y]);
            list.retain_mut(|(e, w)| {
                let outside = !inside(*e);
                if outside {
                    *w = w.shift(w_y, low);
                }
                outside
            });
            lists.push(list);
        }
        self.0
            .push(lists.into_iter().kmerge_by(|a, b| a.0 < b.0).collect());
        Some(())
    }
}

const NIL: usize = usize::MAX;

/// The largest size up to which every integer is exact as an f64
const EXACT: i64 = 1 << 53;

/// In-edges in leftist heaps (one slot per edge, numbered as the edges are), heaviest first and
/// then in edge order, with a shift pending for each subtree. A contraction then merges and
/// reweights its members' in-edges in O(log E) each, and an edge from inside a node is dropped
/// once it reaches the top. For integer weights only: lazy shifts add up in another order than
/// `Lists` does its sums, so they only agree where both are exact. `bound` holds a bound on the
/// size of each node's in-edge weights, and `contract()` stops before any value that `Lists`
/// would work out could pass 2^53.
struct Heaps {
    key: Vec<(i64, i64, i64)>,
    pending: Vec<(i64, i64, i64)>,
    left: Vec<usize>,
    right: Vec<usize>,
    rank: Vec<u32>,
    root: Vec<usize>,
    bound: Vec<i64>,
}

impl Heaps {
    /// The heaps, or None unless every weight is an integer of at most 2^53
    fn new(n: usize, edges: &[(usize, usize, W)]) -> Option<Heaps> {
        let exact = |w: f64| w.is_finite() && w.fract() == 0.0 && w.abs() <= EXACT as f64;
        if !edges.iter().all(|e| exact(e.2.w)) {
            return None;
        }
        let m = edges.len();
        let mut heaps = Heaps {
            key: edges.iter().map(|e| (e.2.f, e.2.k, e.2.w as i64)).collect(),
            pending: vec![(0, 0, 0); m],
            left: vec![NIL; m],
            right: vec![NIL; m],
            rank: vec![1; m],
            root: vec![NIL; n],
            bound: vec![0; n],
        };
        for (i, &(u, v, w)) in edges.iter().enumerate() {
            if u != v {
                heaps.root[v] = heaps.merge(heaps.root[v], i);
                heaps.bound[v] = heaps.bound[v].max(w.w.abs() as i64);
            }
        }
        Some(heaps)
    }

    fn rank_of(&self, x: usize) -> u32 {
        if x == NIL {
            0
        } else {
            self.rank[x]
        }
    }

    fn add(&mut self, x: usize, d: (i64, i64, i64)) {
        for t in [&mut self.key[x], &mut self.pending[x]] {
            *t = (t.0 + d.0, t.1 + d.1, t.2 + d.2);
        }
    }

    fn push_down(&mut self, x: usize) {
        let d = std::mem::take(&mut self.pending[x]);
        if d != (0, 0, 0) {
            for c in [self.left[x], self.right[x]] {
                if c != NIL {
                    self.add(c, d);
                }
            }
        }
    }

    /// Whether the top of heap `a` goes before that of heap `b`
    fn before(&self, a: usize, b: usize) -> bool {
        self.key[a] > self.key[b] || (self.key[a] == self.key[b] && a < b)
    }

    /// The two heaps merged, down their right spines (each O(log E) long)
    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        let (a, b) = if self.before(b, a) { (b, a) } else { (a, b) };
        self.push_down(a);
        let r = self.merge(self.right[a], b);
        self.right[a] = r;
        if self.rank_of(self.left[a]) < self.rank_of(r) {
            self.right[a] = self.left[a];
            self.left[a] = r;
        }
        self.rank[a] = self.rank_of(self.right[a]) + 1;
        a
    }
}

impl InEdges for Heaps {
    fn heaviest_in(&mut self, node: usize, inside: &dyn Fn(usize) -> bool) -> Option<(usize, W)> {
        loop {
            let top = self.root[node];
            if top == NIL {
                return None;
            }
            if inside(top) {
                self.push_down(top);
                self.root[node] = self.merge(self.left[top], self.right[top]);
                continue;
            }
            let (f, k, w) = self.key[top];
            let w = W { f, k, w: w as f64 };
            return w.positive().then_some((top, w));
        }
    }

    fn contract(
        &mut self,
        members: &[(usize, W)],
        low: W,
        _: &dyn Fn(usize) -> bool,
    ) -> Option<()> {
        let mut merged = NIL;
        let mut bound = 0;
        for &(y, w_y) in members {
            let d = (low.f - w_y.f, low.k - w_y.k, low.w as i64 - w_y.w as i64);
            // `Lists` works out w - w_y for each in-edge, and then adds low
            let b = self.bound[y];
            let shifted = b + d.2.abs();
            if b + (w_y.w as i64).abs() > EXACT || shifted > EXACT {
                return None;
            }
            let heap = std::mem::replace(&mut self.root[y], NIL);
            if heap != NIL {
                self.add(heap, d);
            }
            merged = self.merge(merged, heap);
            bound = bound.max(shifted);
        }
        self.root.push(merged);
        self.bound.push(bound);
        Some(())
    }
}

/// Maximum-weight branching (Edmonds 1967, with Karp's 1971 cycle contraction) on nodes
/// `0..n`. Returns indices into `edges`, sorted. Only positive-weight edges can be chosen; ties
/// go to the earliest edge.
///
/// Each round contracts every cycle of the chosen in-edges. A node outside the cycles keeps
/// its in-edges, their weights and so its choice, so only the contracted nodes are rebuilt
/// (their members' in-edges merged and reweighted) and searched from for new cycles, as every
/// new cycle passes through one. Memory stays linear however many rounds there are (about
/// n / 3 on sparse random graphs, one cycle each). With integer weights the in-edges are kept
/// in heaps with lazy shifts (`Heaps`), O(E log E) in all; otherwise, or where the weights
/// grow past 2^53, in lists reweighted in full (`Lists`), a round costing the in-degree of its
/// cycles. Both choose the same edges.
pub(crate) fn max_branching(n: usize, edges: &[(usize, usize, W)]) -> Vec<usize> {
    if let Some(mut heaps) = Heaps::new(n, edges) {
        if let Some(chosen) = contract_rounds(n, edges, &mut heaps) {
            return chosen;
        }
    }
    contract_rounds(n, edges, &mut Lists::new(n, edges)).unwrap_or_default()
}

/// The rounds of `max_branching()` on the in-edges `lists`, or None where those can't keep
/// the weights exactly.
fn contract_rounds(
    n: usize,
    edges: &[(usize, usize, W)],
    lists: &mut impl InEdges,
) -> Option<Vec<usize>> {
    // Nodes 0..n, then one per contracted cycle, with their chosen in-edges
    let mut best: Vec<Option<(usize, W)>> =
        (0..n).map(|v| lists.heaviest_in(v, &|_| false)).collect();
    let mut contracted = vec![false; n];
    // Per cycle: its members with their chosen edges, its lightest chosen edge, and the set
    // roots it joined. The sets of original nodes are joined by size, so that undoing the
    // unions in reverse expands the cycles again.
    let mut members: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut min_edge: Vec<usize> = Vec::new();
    let mut joined: Vec<Vec<usize>> = Vec::new();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut rep: Vec<usize> = (0..n).collect(); // the set root of each node
    let mut label: Vec<usize> = (0..n).collect(); // the node of each set root

    // A node is dead once its chosen edges lead back to a node with none: it can't reach a
    // cycle again, as nothing on that path changes
    let mut dead = vec![false; n];
    let mut visit = vec![0usize; n];
    let mut walks = 0;
    let mut starts: Vec<usize> = (0..n).collect();
    loop {
        // The cycles in the order that a scan from node 0 finds them, with the nodes
        // contracted last numbered first, as only walks from those can reach a new cycle
        let first = walks + 1;
        let mut cycles: Vec<Vec<usize>> = Vec::new();
        for &start in &starts {
            walks += 1;
            let mut walk = Vec::new();
            let mut x = start;
            while !dead[x] && visit[x] < first {
                visit[x] = walks;
                walk.push(x);
                match best[x] {
                    Some((e, _)) => x = label[root_of(&parent, edges[e].0)],
                    None => break,
                }
            }
            if !dead[x] && visit[x] == walks && best[x].is_some() {
                if let Some(pos) = walk.iter().position(|&y| y == x) {
                    cycles.push(walk.split_off(pos));
                }
            } else if dead[x] || best[x].is_none() {
                for y in walk {
                    dead[y] = true;
                }
            }
        }
        if cycles.is_empty() {
            break;
        }

        starts.clear();
        for cycle in cycles {
            let ms: Vec<(usize, usize, W)> = cycle
                .iter()
                .filter_map(|&y| best[y].map(|(e, w)| (y, e, w)))
                .collect();
            let Some(&head) = ms.first() else {
                continue;
            };
            let low = ms[1..].iter().fold(head, |a, &b| {
                if b.2.cmp(&a.2) == Ordering::Less {
                    b
                } else {
                    a
                }
            });
            let c = best.len();
            let base = ms
                .iter()
                .map(|m| rep[m.0])
                .max_by_key(|&r| size[r])
                .unwrap_or(rep[head.0]);
            let mut roots = Vec::new();
            for &(y, _, _) in &ms {
                let r = rep[y];
                if r != base {
                    parent[r] = base;
                    size[base] += size[r];
                    roots.push(r);
                }
                contracted[y] = true;
            }
            rep.push(base);
            label[base] = c;

            // In-edges from outside the cycle, reweighted as Karp's contraction does
            let inside = |e: usize| root_of(&parent, edges[e].0) == base;
            let weights: Vec<(usize, W)> = ms.iter().map(|&(y, _, w)| (y, w)).collect();
            lists.contract(&weights, low.2, &inside)?;
            best.push(lists.heaviest_in(c, &inside));
            contracted.push(false);
            dead.push(false);
            visit.push(0);
            members.push(ms.iter().map(|&(y, e, _)| (y, e)).collect());
            min_edge.push(low.1);
            joined.push(roots);
            starts.push(c);
        }
    }

    // Expand the cycles, last first: the member that the chosen edge enters drops its own
    // chosen edge, and a cycle that nothing enters drops its lightest one
    let mut entering: Vec<Option<usize>> = best
        .iter()
        .zip(&contracted)
        .map(|(b, &done)| if done { None } else { b.map(|(e, _)| e) })
        .collect();
    let mut chosen: Vec<usize> = entering.iter().flatten().copied().collect();
    for c in (n..best.len()).rev() {
        let k = c - n;
        for &r in &joined[k] {
            parent[r] = r;
        }
        for &(y, _) in &members[k] {
            label[rep[y]] = y;
        }
        let drop = match entering[c] {
            Some(e) => {
                let v = label[root_of(&parent, edges[e].1)];
                entering[v] = Some(e);
                best[v].map(|(b, _)| b)
            }
            None => Some(min_edge[k]),
        };
        for &(y, e) in &members[k] {
            if Some(e) != drop {
                entering[y] = Some(e);
                chosen.push(e);
            }
        }
    }
    chosen.sort_unstable();
    Some(chosen)
}

// ---------------------------------------------------------------------------------------------
// Edge partitions: included, excluded and open edges
// ---------------------------------------------------------------------------------------------

const OPEN: u8 = 0;
const INCLUDED: u8 = 1;
const EXCLUDED: u8 = 2;

/// The state of every edge (indexed like `edge_ids`) for the given included and excluded IDs.
fn partition_state(edge_ids: &[u64], include: &[u64], exclude: &[u64]) -> PyResult<Vec<u8>> {
    let pos: FxHashMap<u64, usize> = edge_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut state = vec![OPEN; edge_ids.len()];
    for (list, mark) in [(include, INCLUDED), (exclude, EXCLUDED)] {
        for id in list {
            let Some(&i) = pos.get(id) else {
                return value_err(format!("Edge with ID {id} not found in graph"));
            };
            if state[i] != OPEN && state[i] != mark {
                return value_err(format!("edge {id} is both included and excluded"));
            }
            state[i] = mark;
        }
    }
    Ok(state)
}

/// A pending partition in the Sörensen-Janssens enumeration: its optimum tree (edge indices)
/// with `key` (smaller is better) and `seq` (insertion order, to break ties).
struct Pending {
    key: f64,
    seq: u64,
    tree: Vec<usize>,
    state: Vec<u8>,
}

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Pending {
    // Reversed, so the max-heap `BinaryHeap` pops the smallest (key, seq) first
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .key
            .total_cmp(&self.key)
            .then(other.seq.cmp(&self.seq))
    }
}

/// Sörensen and Janssens (2005) partition scheme: after yielding the optimum tree of a
/// partition, split the rest of the partition on each of the tree's open edges in turn (the
/// edge excluded, then included for the following splits), solving each part with `solve`.
/// The best-first heap then yields every feasible tree exactly once, best first.
fn split_partition(
    heap: &mut BinaryHeap<Pending>,
    seq: &mut u64,
    entry: &Pending,
    mut solve: impl FnMut(&[u8]) -> Option<(f64, Vec<usize>)>,
) {
    let mut state = entry.state.clone();
    for &e in &entry.tree {
        if state[e] != OPEN {
            continue;
        }
        state[e] = EXCLUDED;
        if let Some((key, tree)) = solve(&state) {
            *seq += 1;
            heap.push(Pending {
                key,
                seq: *seq,
                tree,
                state: state.clone(),
            });
        }
        state[e] = INCLUDED;
    }
}

// ---------------------------------------------------------------------------------------------
// Optimum branchings and arborescences with constraints
// ---------------------------------------------------------------------------------------------

/// Node count, directed edges `(source index, target index, signed value)`, and edge IDs.
type BranchingEdges = (usize, Vec<(usize, usize, f64)>, Vec<u64>);

/// Directed edges `(source index, target index, signed value)` and their IDs, in storage
/// order. The value is negated for minimum problems, so every problem is a maximization.
fn branching_edges(
    py: Python,
    graph: &Graph,
    sign: f64,
    weight_attr: Option<&str>,
) -> PyResult<BranchingEdges> {
    if !graph.is_directed() {
        return value_err("branchings and arborescences require a directed graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let mut edges = Vec::new();
    let mut edge_ids = Vec::new();
    for e in graph.get_edges_internal() {
        let w = edge_value(py, e, weight_attr)?;
        if w.is_nan() {
            return value_err("edge values must not be NaN");
        }
        edges.push((idx[&e.source], idx[&e.target], sign * w));
        edge_ids.push(e.id);
    }
    Ok((ids.len(), edges, edge_ids))
}

/// The optimum branching (or spanning arborescence) that uses every included edge and no
/// excluded one, as sorted edge indices, or None when no such branching exists.
fn constrained_branching(
    n: usize,
    edges: &[(usize, usize, f64)],
    state: &[u8],
    spanning: bool,
) -> Option<Vec<usize>> {
    let mut sub = Vec::with_capacity(edges.len());
    let mut origin = Vec::with_capacity(edges.len());
    let mut forced = 0;
    for (i, &(u, v, w)) in edges.iter().enumerate() {
        if state[i] == EXCLUDED {
            continue;
        }
        let f = (state[i] == INCLUDED) as i64;
        forced += f as usize;
        sub.push((
            u,
            v,
            W {
                f,
                k: spanning as i64,
                w,
            },
        ));
        origin.push(i);
    }
    let mut chosen: Vec<usize> = max_branching(n, &sub)
        .into_iter()
        .map(|j| origin[j])
        .collect();
    if chosen.iter().filter(|&&i| state[i] == INCLUDED).count() != forced
        || (spanning && n > 0 && chosen.len() != n - 1)
    {
        return None;
    }
    chosen.sort_unstable();
    Some(chosen)
}

/// Optimum branching or spanning arborescence: the chosen edge IDs, in source edge order.
///
/// `kind` is one of `"max_branching"`, `"min_branching"`, `"max_arborescence"` and
/// `"min_arborescence"`. A minimum branching maximizes the negated weights, so it only uses
/// negative-weight edges (as in NetworkX); spanning arborescences raise when none exists.
/// The result uses every `include` edge and no `exclude` edge, or the call raises.
#[pyfunction]
#[pyo3(signature = (graph, kind, weight_attr=None, include=Vec::new(), exclude=Vec::new()))]
pub fn optimum_branching(
    py: Python,
    graph: &Graph,
    kind: &str,
    weight_attr: Option<&str>,
    include: Vec<u64>,
    exclude: Vec<u64>,
) -> PyResult<Vec<u64>> {
    if !graph.is_directed() {
        return value_err("branchings and arborescences require a directed graph");
    }
    let (spanning, sign) = match kind {
        "max_branching" => (false, 1.0),
        "min_branching" => (false, -1.0),
        "max_arborescence" => (true, 1.0),
        "min_arborescence" => (true, -1.0),
        _ => return value_err(format!("unknown branching kind {kind:?}")),
    };
    let (n, edges, edge_ids) = branching_edges(py, graph, sign, weight_attr)?;
    let state = partition_state(&edge_ids, &include, &exclude)?;
    match constrained_branching(n, &edges, &state, spanning) {
        Some(chosen) => Ok(chosen.into_iter().map(|i| edge_ids[i]).collect()),
        None if include.is_empty() && exclude.is_empty() => value_err(
            "no spanning arborescence exists: not every node can be reached from a single root",
        ),
        None => value_err(format!(
            "no {} uses every included edge and avoids every excluded one",
            if spanning {
                "spanning arborescence"
            } else {
                "branching"
            }
        )),
    }
}

/// Lazy enumeration of the spanning arborescences of a directed graph from best to worst
/// (Sörensen and Janssens' partitions, solved with Edmonds' algorithm), restricted to those
/// that use every included edge and no excluded one. Each item is a list of edge IDs.
#[pyclass(module = "edgecase._core")]
pub struct ArborescenceIter {
    n: usize,
    edges: Vec<(usize, usize, f64)>,
    edge_ids: Vec<u64>,
    heap: BinaryHeap<Pending>,
    seq: u64,
    last: Option<Pending>,
}

impl ArborescenceIter {
    fn solve(n: usize, edges: &[(usize, usize, f64)], state: &[u8]) -> Option<(f64, Vec<usize>)> {
        let tree = constrained_branching(n, edges, state, true)?;
        let total: f64 = tree.iter().map(|&i| edges[i].2).sum();
        Some((-total, tree))
    }
}

#[pymethods]
impl ArborescenceIter {
    #[new]
    #[pyo3(signature = (graph, minimum=true, weight_attr=None, include=Vec::new(), exclude=Vec::new()))]
    fn new(
        py: Python,
        graph: &Graph,
        minimum: bool,
        weight_attr: Option<&str>,
        include: Vec<u64>,
        exclude: Vec<u64>,
    ) -> PyResult<Self> {
        let sign = if minimum { -1.0 } else { 1.0 };
        let (n, edges, edge_ids) = branching_edges(py, graph, sign, weight_attr)?;
        let state = partition_state(&edge_ids, &include, &exclude)?;
        if constrained_branching(n, &edges, &vec![OPEN; edges.len()], true).is_none() {
            return value_err(
                "no spanning arborescence exists: not every node can be reached from a single root",
            );
        }
        let mut heap = BinaryHeap::new();
        if let Some((key, tree)) = Self::solve(n, &edges, &state) {
            heap.push(Pending {
                key,
                seq: 0,
                tree,
                state,
            });
        }
        Ok(ArborescenceIter {
            n,
            edges,
            edge_ids,
            heap,
            seq: 0,
            last: None,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<Vec<u64>> {
        // The last tree's partition is split only when the next one is asked for (one solve
        // per tree edge), so the best tree costs a single solve
        if let Some(entry) = self.last.take() {
            let (n, edges) = (self.n, &self.edges);
            split_partition(&mut self.heap, &mut self.seq, &entry, |state| {
                Self::solve(n, edges, state)
            });
        }
        let entry = self.heap.pop()?;
        let tree = entry.tree.iter().map(|&i| self.edge_ids[i]).collect();
        self.last = Some(entry);
        Some(tree)
    }
}

// ---------------------------------------------------------------------------------------------
// Spanning trees with constraints (Kruskal)
// ---------------------------------------------------------------------------------------------

/// Undirected view of the edges for Kruskal: index pairs, values, IDs (storage order), and the
/// edge indices sorted best first (stable, so ties keep storage order).
struct KruskalData {
    n: usize,
    pairs: Vec<(usize, usize)>,
    values: Vec<f64>,
    edge_ids: Vec<u64>,
    order: Vec<usize>,
}

fn kruskal_data(
    py: Python,
    graph: &Graph,
    minimum: bool,
    weight_attr: Option<&str>,
) -> PyResult<KruskalData> {
    let (ids, idx) = sorted_ids(graph);
    let mut pairs = Vec::new();
    let mut values = Vec::new();
    let mut edge_ids = Vec::new();
    for e in graph.get_edges_internal() {
        let w = edge_value(py, e, weight_attr)?;
        if w.is_nan() {
            return value_err("edge values must not be NaN");
        }
        pairs.push((idx[&e.source], idx[&e.target]));
        values.push(w);
        edge_ids.push(e.id);
    }
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    if minimum {
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    } else {
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    }
    Ok(KruskalData {
        n: ids.len(),
        pairs,
        values,
        edge_ids,
        order,
    })
}

/// Kruskal's algorithm on a partition: every included edge first (in storage order), then the
/// open edges best first, never an excluded one. Returns the chosen edge indices (a spanning
/// forest), or None when the included edges contain a cycle.
fn partition_kruskal(data: &KruskalData, state: &[u8]) -> Option<Vec<usize>> {
    let need = data.n.saturating_sub(1);
    let mut parent: Vec<usize> = (0..data.n).collect();
    let mut tree = Vec::with_capacity(need);
    let included = (0..state.len()).filter(|&i| state[i] == INCLUDED);
    let open = data.order.iter().copied().filter(|&i| state[i] == OPEN);
    for (i, forced) in included.map(|i| (i, true)).chain(open.map(|i| (i, false))) {
        if !forced && tree.len() == need {
            break;
        }
        let (a, b) = data.pairs[i];
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra == rb {
            if forced {
                return None;
            }
            continue;
        }
        parent[ra] = rb;
        tree.push(i);
    }
    Some(tree)
}

/// Minimum (or maximum) spanning forest that uses every `include` edge and no `exclude` edge
/// (NetworkX's `partition_spanning_tree`), direction ignored. Returns edge IDs, included edges
/// first, then in the order Kruskal picked them.
#[pyfunction]
#[pyo3(signature = (graph, minimum=true, weight_attr=None, include=Vec::new(), exclude=Vec::new()))]
pub fn partition_spanning_tree(
    py: Python,
    graph: &Graph,
    minimum: bool,
    weight_attr: Option<&str>,
    include: Vec<u64>,
    exclude: Vec<u64>,
) -> PyResult<Vec<u64>> {
    let data = kruskal_data(py, graph, minimum, weight_attr)?;
    let state = partition_state(&data.edge_ids, &include, &exclude)?;
    match partition_kruskal(&data, &state) {
        Some(tree) => Ok(tree.into_iter().map(|i| data.edge_ids[i]).collect()),
        None => value_err("the included edges contain a cycle"),
    }
}

/// Lazy enumeration of the spanning trees of a connected graph (direction ignored) from
/// lightest to heaviest, or heaviest to lightest (Sörensen and Janssens' partitions, solved
/// with Kruskal's algorithm), restricted to those that use every included edge and no excluded
/// one. Each item is a list of edge IDs.
#[pyclass(module = "edgecase._core")]
pub struct SpanningTreeIter {
    data: KruskalData,
    minimum: bool,
    heap: BinaryHeap<Pending>,
    seq: u64,
    last: Option<Pending>,
}

impl SpanningTreeIter {
    fn solve(data: &KruskalData, minimum: bool, state: &[u8]) -> Option<(f64, Vec<usize>)> {
        let tree = partition_kruskal(data, state)?;
        if tree.len() != data.n.saturating_sub(1) {
            return None;
        }
        let total: f64 = tree.iter().map(|&i| data.values[i]).sum();
        Some((if minimum { total } else { -total }, tree))
    }
}

#[pymethods]
impl SpanningTreeIter {
    #[new]
    #[pyo3(signature = (graph, minimum=true, weight_attr=None, include=Vec::new(), exclude=Vec::new()))]
    fn new(
        py: Python,
        graph: &Graph,
        minimum: bool,
        weight_attr: Option<&str>,
        include: Vec<u64>,
        exclude: Vec<u64>,
    ) -> PyResult<Self> {
        let data = kruskal_data(py, graph, minimum, weight_attr)?;
        let state = partition_state(&data.edge_ids, &include, &exclude)?;
        if !spans(data.n, data.pairs.iter().copied()) {
            return value_err("the graph is disconnected, so it has no spanning tree");
        }
        let mut heap = BinaryHeap::new();
        if let Some((key, tree)) = Self::solve(&data, minimum, &state) {
            heap.push(Pending {
                key,
                seq: 0,
                tree,
                state,
            });
        }
        Ok(SpanningTreeIter {
            data,
            minimum,
            heap,
            seq: 0,
            last: None,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<Vec<u64>> {
        // As for arborescences, the last tree's partition is split only now
        if let Some(entry) = self.last.take() {
            let (data, minimum) = (&self.data, self.minimum);
            split_partition(&mut self.heap, &mut self.seq, &entry, |state| {
                Self::solve(data, minimum, state)
            });
        }
        let entry = self.heap.pop()?;
        let tree = entry.tree.iter().map(|&i| self.data.edge_ids[i]).collect();
        self.last = Some(entry);
        Some(tree)
    }
}

/// The values of the given edges (see the module notes), in the given order.
#[pyfunction]
#[pyo3(signature = (graph, edge_ids, weight_attr=None))]
pub fn edge_values(
    py: Python,
    graph: &Graph,
    edge_ids: Vec<u64>,
    weight_attr: Option<&str>,
) -> PyResult<Vec<f64>> {
    edges_or_raise(graph, &edge_ids)
        .map(|e| edge_value(py, e?, weight_attr))
        .collect()
}

/// `(source, target, value)` for each of the given edges, in the given order, the values as
/// `edge_values()` gives them.
#[pyfunction]
#[pyo3(signature = (graph, edge_ids, weight_attr=None))]
pub fn edge_triples(
    py: Python,
    graph: &Graph,
    edge_ids: Vec<u64>,
    weight_attr: Option<&str>,
) -> PyResult<Vec<(u64, u64, f64)>> {
    edges_or_raise(graph, &edge_ids)
        .map(|e| {
            let e = e?;
            Ok((e.source, e.target, edge_value(py, e, weight_attr)?))
        })
        .collect()
}

/// The edge with each ID, in order, or an error for an ID that isn't an edge's
fn edges_or_raise<'a>(
    graph: &'a Graph,
    edge_ids: &'a [u64],
) -> impl Iterator<Item = PyResult<&'a Edge>> + 'a {
    let edges = graph.edges_by_ids(edge_ids);
    edge_ids.iter().zip(edges).map(|(&eid, e)| match e {
        Some(e) => Ok(e),
        None => value_err(format!("Edge with ID {eid} not found in graph")),
    })
}

/// A graph with every node of `graph` (or only `node_ids`, if given) and only the given edges,
/// with the same directedness and weighting. Node and edge IDs, labels, weights and (copied)
/// attributes are all kept.
#[pyfunction]
#[pyo3(signature = (graph, edge_ids, node_ids=None))]
pub fn spanning_subgraph(
    py: Python,
    graph: &Graph,
    edge_ids: Vec<u64>,
    node_ids: Option<Vec<u64>>,
) -> PyResult<Graph> {
    let mut result = Graph::new_rust(graph.is_directed(), graph.is_weighted());
    let ids = match node_ids {
        Some(mut ids) => {
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        None => sorted_ids(graph).0,
    };
    let nodes = graph.get_nodes();
    for id in ids {
        let Some(node) = nodes.get(&id) else {
            return value_err(format!("Node with ID {id} not found in graph"));
        };
        let attributes = match &node.attributes {
            Some(d) => Some(d.bind(py).copy()?.unbind()),
            None => None,
        };
        result.add_node_rust(Node {
            id,
            label: node.label.clone(),
            attributes,
            types: node.types,
            time: node.time.clone(),
        })?;
    }
    for e in edges_or_raise(graph, &edge_ids) {
        let e = e?;
        let eid = e.id;
        let attributes = match &e.attributes {
            Some(d) => Some(d.bind(py).copy()?.unbind()),
            None => None,
        };
        result.add_edge_rust(Edge {
            id: eid,
            source: e.source,
            target: e.target,
            weight: e.weight,
            attributes,
            types: e.types,
            time: e.time.clone(),
            key: e.key.clone(),
        })?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------------------------
// Counting and sampling spanning trees
// ---------------------------------------------------------------------------------------------

/// Exact determinant of an integer matrix by Bareiss' fraction-free elimination, or None on
/// i128 overflow.
fn bareiss(mut a: Vec<Vec<i128>>) -> Option<i128> {
    let n = a.len();
    let mut sign = 1i128;
    let mut prev = 1i128;
    for k in 0..n {
        if a[k][k] == 0 {
            let Some(swap) = (k + 1..n).find(|&r| a[r][k] != 0) else {
                return Some(0);
            };
            a.swap(k, swap);
            sign = -sign;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                let x = a[i][j].checked_mul(a[k][k])?;
                let y = a[i][k].checked_mul(a[k][j])?;
                a[i][j] = x.checked_sub(y)? / prev;
            }
        }
        prev = a[k][k];
    }
    if n == 0 {
        return Some(1);
    }
    Some(sign * a[n - 1][n - 1])
}

/// Number of spanning trees (undirected) or of spanning arborescences rooted at `root` and
/// directed away from it, by Kirchhoff's matrix-tree theorem. With `weighted`, each tree
/// counts as the product of its edge weights. Unweighted counts are exact integers.
#[pyfunction]
#[pyo3(signature = (graph, root=None, weighted=false))]
pub fn number_of_spanning_trees(
    py: Python,
    graph: &Graph,
    root: Option<u64>,
    weighted: bool,
) -> PyResult<PyObject> {
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    if n == 0 {
        return value_err("the graph must contain at least one node");
    }
    let directed = graph.is_directed();
    let skip = match (directed, root) {
        (true, None) => return value_err("root= must be given for a directed graph"),
        (true, Some(r)) => match idx.get(&r) {
            Some(&i) => i,
            None => return value_err(format!("Root node {r} does not exist")),
        },
        (false, _) => 0,
    };
    let edges: Vec<(usize, usize, f64)> = graph
        .get_edges_internal()
        .iter()
        .filter(|e| e.source != e.target)
        .map(|e| {
            (
                idx[&e.source],
                idx[&e.target],
                if weighted {
                    e.weight.unwrap_or(1.0)
                } else {
                    1.0
                },
            )
        })
        .collect();
    if !spans(n, edges.iter().map(|&(a, b, _)| (a, b))) {
        return Ok(if weighted {
            0.0f64.into_pyobject(py)?.into_any().unbind()
        } else {
            0i64.into_pyobject(py)?.into_any().unbind()
        });
    }
    // Laplacian (out-degree convention for undirected, in-degree for arborescences)
    let mut lap = vec![vec![0.0f64; n]; n];
    for &(a, b, w) in &edges {
        lap[a][b] -= w;
        lap[b][b] += w;
        if !directed {
            lap[b][a] -= w;
            lap[a][a] += w;
        }
    }
    let keep: Vec<usize> = (0..n).filter(|&i| i != skip).collect();
    let m = keep.len();
    if !weighted {
        let minor: Vec<Vec<i128>> = keep
            .iter()
            .map(|&i| keep.iter().map(|&j| lap[i][j] as i128).collect())
            .collect();
        if let Some(det) = bareiss(minor.clone()) {
            return Ok(det.into_pyobject(py)?.into_any().unbind());
        }
        // Too large for 128 bits: residues modulo enough 61-bit primes to pin the value down
        // (Hadamard's bound), combined into an exact integer by the Python wrapper (CRT)
        let bits: f64 = minor
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1.0)
                    .log2()
            })
            .sum();
        let count = (bits / 60.0).ceil() as usize + 2;
        let mut residues = Vec::with_capacity(count);
        let mut p = (1u64 << 61) - 1;
        while residues.len() < count {
            if is_prime(p) {
                residues.push((p, det_mod(&minor, p)));
            }
            p -= 2;
        }
        return Ok(residues.into_pyobject(py)?.into_any().unbind());
    }
    let det = na::DMatrix::from_fn(m, m, |i, j| lap[keep[i]][keep[j]]).determinant();
    Ok(det.into_pyobject(py)?.into_any().unbind())
}

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

fn pow_mod(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, a, p);
        }
        a = mul_mod(a, a, p);
        e >>= 1;
    }
    r
}

/// Deterministic Miller-Rabin for 64-bit integers.
fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let bases = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &b in &bases {
        if n % b == 0 {
            return n == b;
        }
    }
    let (mut d, mut r) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        r += 1;
    }
    'outer: for &a in &bases {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..r {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

/// Determinant of an integer matrix modulo the prime `p` (Gaussian elimination).
fn det_mod(a: &[Vec<i128>], p: u64) -> u64 {
    let n = a.len();
    let mut m: Vec<Vec<u64>> = a
        .iter()
        .map(|row| {
            row.iter()
                .map(|&x| x.rem_euclid(p as i128) as u64)
                .collect()
        })
        .collect();
    let mut det = 1u64;
    for k in 0..n {
        let Some(piv) = (k..n).find(|&r| m[r][k] != 0) else {
            return 0;
        };
        if piv != k {
            m.swap(piv, k);
            det = p - det;
        }
        det = mul_mod(det, m[k][k], p);
        let inv = pow_mod(m[k][k], p - 2, p);
        for i in k + 1..n {
            if m[i][k] == 0 {
                continue;
            }
            let f = mul_mod(m[i][k], inv, p);
            for j in k..n {
                let sub = mul_mod(f, m[k][j], p);
                m[i][j] = (m[i][j] + p - sub) % p;
            }
        }
    }
    det % p
}

/// A random spanning tree of a connected undirected graph, chosen with probability
/// proportional to the product of its edge weights (uniformly when unweighted), by
/// Wilson's loop-erased random walk algorithm. Returns edge IDs.
#[pyfunction]
#[pyo3(signature = (graph, weighted=false, seed=None))]
pub fn random_spanning_tree(
    graph: &Graph,
    weighted: bool,
    seed: Option<Seed>,
) -> PyResult<Vec<u64>> {
    let seed = seed.map(u64::from);
    if graph.is_directed() {
        return value_err("random_spanning_tree() requires an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    // adjacency: (neighbor, edge id, cumulative weight)
    let mut adj: Vec<Vec<(usize, u64, f64)>> = vec![Vec::new(); n];
    for e in graph.get_edges_internal() {
        if e.source == e.target {
            continue;
        }
        let w = if weighted {
            e.weight.unwrap_or(1.0)
        } else {
            1.0
        };
        if !(0.0..f64::INFINITY).contains(&w) {
            // An infinite weight swamps the walk's cumulative sampling, so it never ends
            return value_err("edge weights must be finite and non-negative");
        }
        if w == 0.0 {
            continue;
        }
        let (a, b) = (idx[&e.source], idx[&e.target]);
        adj[a].push((b, e.id, w));
        adj[b].push((a, e.id, w));
    }
    if n == 0
        || !spans(
            n,
            adj.iter()
                .enumerate()
                .flat_map(|(a, l)| l.iter().map(move |&(b, _, _)| (a, b))),
        )
    {
        return value_err("the graph must be non-empty and connected (positive-weight edges)");
    }
    let mut rng = match seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_entropy(),
    };
    Ok(wilson(adj, &mut rng))
}

/// Wilson's algorithm on an adjacency list of `(neighbor, edge id, weight)` entries (the
/// graph must be connected): a spanning tree drawn with probability proportional to the
/// product of its edge weights, as edge IDs.
fn wilson(mut adj: Vec<Vec<(usize, u64, f64)>>, rng: &mut ChaCha8Rng) -> Vec<u64> {
    let n = adj.len();
    for list in adj.iter_mut() {
        let mut total = 0.0;
        for item in list.iter_mut() {
            total += item.2;
            item.2 = total;
        }
    }
    let mut in_tree = vec![false; n];
    let mut next: Vec<(usize, u64)> = vec![(0, 0); n];
    in_tree[rng.gen_range(0..n)] = true;
    let mut tree = Vec::with_capacity(n.saturating_sub(1));
    for start in 0..n {
        let mut u = start;
        while !in_tree[u] {
            let list = &adj[u];
            let r = rng.gen::<f64>() * list[list.len() - 1].2;
            let k = list.partition_point(|item| item.2 <= r).min(list.len() - 1);
            next[u] = (list[k].0, list[k].1);
            u = list[k].0;
        }
        let mut u = start;
        while !in_tree[u] {
            in_tree[u] = true;
            tree.push(next[u].1);
            u = next[u].0;
        }
    }
    tree
}

/// A random spanning tree of a connected undirected graph, drawn with probability
/// proportional to the *sum* of its edge weights (NetworkX's additive distribution).
///
/// The distribution is an exact mixture: since `P(T) ∝ Σ_{e ∈ T} w(e)`, first pick one edge
/// `e` with probability proportional to `w(e) τ(G / e)`, the weight of the trees through `e`,
/// then a uniform spanning tree of `G` with `e` contracted, plus `e`. By Kirchhoff,
/// `τ(G / e) / τ(G)` is the effective resistance `R(e)` between the ends of `e` with unit
/// resistors, read off the inverse of the grounded Laplacian. Returns edge IDs.
#[pyfunction]
#[pyo3(signature = (graph, seed=None))]
pub fn random_spanning_tree_additive(graph: &Graph, seed: Option<Seed>) -> PyResult<Vec<u64>> {
    let seed = seed.map(u64::from);
    if graph.is_directed() {
        return value_err("random_spanning_tree() requires an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let mut edges: Vec<(usize, usize, u64, f64)> = Vec::new();
    for e in graph.get_edges_internal() {
        if e.source == e.target {
            continue;
        }
        let w = e.weight.unwrap_or(1.0);
        if w.is_nan() || w < 0.0 {
            return value_err("edge weights must be non-negative");
        }
        edges.push((idx[&e.source], idx[&e.target], e.id, w));
    }
    if n == 0 || !spans(n, edges.iter().map(|&(a, b, _, _)| (a, b))) {
        return value_err("the graph must be non-empty and connected");
    }
    if n == 1 {
        return Ok(Vec::new());
    }

    // Effective resistances from the Laplacian grounded at the last node
    let m = n - 1;
    let mut lap = na::DMatrix::<f64>::zeros(m, m);
    for &(a, b, _, _) in &edges {
        if a < m {
            lap[(a, a)] += 1.0;
        }
        if b < m {
            lap[(b, b)] += 1.0;
        }
        if a < m && b < m {
            lap[(a, b)] -= 1.0;
            lap[(b, a)] -= 1.0;
        }
    }
    let Some(chol) = lap.cholesky() else {
        return value_err("the Laplacian of the graph could not be factorized");
    };
    let inv = chol.inverse();
    let at = |a: usize, b: usize| if a < m && b < m { inv[(a, b)] } else { 0.0 };
    let mut cumulative = Vec::with_capacity(edges.len());
    let mut total = 0.0;
    for &(a, b, _, w) in &edges {
        let r = (at(a, a) + at(b, b) - 2.0 * at(a, b)).max(0.0);
        total += w * r;
        cumulative.push(total);
    }
    if total.is_nan() || total <= 0.0 {
        return value_err("every spanning tree has total weight zero");
    }

    let mut rng = match seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_entropy(),
    };
    let r = rng.gen::<f64>() * total;
    let pick = cumulative.partition_point(|&c| c <= r).min(edges.len() - 1);
    let (pa, pb, pid, _) = edges[pick];

    // Uniform tree of the graph with the picked edge contracted (pb merged into pa); copies
    // of the picked edge become self-loops and drop out
    let merged = |x: usize| {
        let x = if x == pb { pa } else { x };
        if x > pb {
            x - 1
        } else {
            x
        }
    };
    let mut adj: Vec<Vec<(usize, u64, f64)>> = vec![Vec::new(); n - 1];
    for &(a, b, id, _) in &edges {
        let (a, b) = (merged(a), merged(b));
        if a != b {
            adj[a].push((b, id, 1.0));
            adj[b].push((a, id, 1.0));
        }
    }
    let mut tree = vec![pid];
    tree.extend(wilson(adj, &mut rng));
    Ok(tree)
}

// ---------------------------------------------------------------------------------------------
// Joining rooted trees
// ---------------------------------------------------------------------------------------------

/// A new rooted tree: a fresh root joined to the root of every given tree (NetworkX's
/// `join_trees`). The root gets ID 1 and the copied nodes the following IDs, tree by tree in
/// ascending ID order; node `i` is labeled `first_label + i - 1`. Attributes and weights are
/// copied, and with `label_attribute` the old label (or ID, when unlabeled) of every copied
/// node is stored under that attribute. Edges to the subtree roots point away from the root.
#[pyfunction]
#[pyo3(signature = (trees, roots, label_attribute=None, first_label=1))]
pub fn join_trees(
    py: Python,
    trees: Vec<PyRef<Graph>>,
    roots: Vec<u64>,
    label_attribute: Option<&str>,
    first_label: i64,
) -> PyResult<Graph> {
    let (directed, weighted) = match trees.first() {
        Some(t) => (t.is_directed(), t.is_weighted()),
        None => (false, false),
    };
    if trees.len() != roots.len() {
        return value_err("join_trees() needs one root per tree");
    }
    let mut result = Graph::new_rust(directed, weighted);
    let label = |id: u64| Some((first_label + id as i64 - 1).to_string());
    result.add_node_rust(Node {
        id: 1,
        label: label(1),
        attributes: None,
        types: 0,
        time: None,
    })?;
    let mut next = 2u64;
    let mut new_roots = Vec::with_capacity(trees.len());
    for (tree, &root) in trees.iter().zip(&roots) {
        if tree.is_directed() != directed {
            return value_err("the trees must all be directed or all undirected");
        }
        let (ids, idx) = sorted_ids(tree);
        let Some(&root_pos) = idx.get(&root) else {
            return value_err(format!("Node with ID {root} not found in graph"));
        };
        new_roots.push(next + root_pos as u64);
        let nodes = tree.get_nodes();
        for &old in &ids {
            let node = &nodes[&old];
            let id = next + idx[&old] as u64;
            let attributes = match (&node.attributes, label_attribute) {
                (attrs, None) => crate::graph::copy_attrs(py, attrs),
                (attrs, Some(name)) => {
                    let dict = match attrs {
                        Some(d) => d.bind(py).copy()?,
                        None => PyDict::new(py),
                    };
                    match &node.label {
                        Some(l) => dict.set_item(name, l)?,
                        None => dict.set_item(name, old)?,
                    }
                    Some(dict.unbind())
                }
            };
            result.add_node_rust(Node {
                id,
                label: label(id),
                attributes,
                types: node.types,
                time: node.time.clone(),
            })?;
        }
        for e in tree.get_edges_internal() {
            result.add_edge_rust(Edge {
                id: 0,
                source: next + idx[&e.source] as u64,
                target: next + idx[&e.target] as u64,
                weight: e.weight,
                attributes: crate::graph::copy_attrs(py, &e.attributes),
                types: e.types,
                time: e.time.clone(),
                key: e.key.clone(),
            })?;
        }
        next += ids.len() as u64;
    }
    for target in new_roots {
        let weight = if weighted { Some(1.0) } else { None };
        result.add_edge_rust(Edge {
            id: 0,
            source: 1,
            target,
            weight,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------------------------
// Recognition and Prüfer sequences
// ---------------------------------------------------------------------------------------------

/// True for a directed forest in which every node has at most one incoming edge.
#[pyfunction]
pub fn is_branching(graph: &Graph) -> bool {
    if !graph.is_directed() || graph.get_node_ids().is_empty() {
        return false;
    }
    let (_, idx) = sorted_ids(graph);
    let n = idx.len();
    let mut indeg = vec![0usize; n];
    let mut parent: Vec<usize> = (0..n).collect();
    for e in graph.get_edges_internal() {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        indeg[b] += 1;
        if indeg[b] > 1 {
            return false;
        }
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra == rb {
            return false;
        }
        parent[ra] = rb;
    }
    true
}

/// Prüfer sequence of an undirected tree, ranking nodes by ascending ID. Returns node IDs.
#[pyfunction]
pub fn to_prufer_sequence(graph: &Graph) -> PyResult<Vec<u64>> {
    if graph.is_directed() {
        return value_err("to_prufer_sequence() requires an undirected tree");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    if n < 2 {
        return value_err("the Prüfer sequence is undefined for trees with fewer than two nodes");
    }
    let edges = graph.get_edges_internal();
    let pairs: Vec<(usize, usize)> = edges
        .iter()
        .map(|e| (idx[&e.source], idx[&e.target]))
        .collect();
    if pairs.len() != n - 1
        || pairs.iter().any(|&(a, b)| a == b)
        || !spans(n, pairs.iter().copied())
    {
        return value_err("the graph is not a tree");
    }
    let mut adj = vec![Vec::new(); n];
    let mut degree = vec![0usize; n];
    for &(a, b) in &pairs {
        adj[a].push(b);
        adj[b].push(a);
        degree[a] += 1;
        degree[b] += 1;
    }
    let mut removed = vec![false; n];
    let mut index = (0..n).find(|&k| degree[k] == 1).unwrap();
    let mut u = index;
    let mut result = Vec::with_capacity(n - 2);
    for _ in 0..n - 2 {
        let v = *adj[u].iter().find(|&&v| !removed[v]).unwrap();
        removed[u] = true;
        result.push(ids[v]);
        degree[v] -= 1;
        if v < index && degree[v] == 1 {
            u = v;
        } else {
            index = (index + 1..n)
                .find(|&k| degree[k] == 1 && !removed[k])
                .unwrap();
            u = index;
        }
    }
    Ok(result)
}

/// The tree on nodes `0..len + 2` encoded by a Prüfer sequence, as edge pairs.
#[pyfunction]
pub fn from_prufer_sequence(sequence: Vec<i64>) -> PyResult<Vec<(usize, usize)>> {
    let n = sequence.len() + 2;
    let mut degree = vec![1usize; n];
    for &v in &sequence {
        if v < 0 || v as usize >= n {
            return value_err(format!(
                "invalid Prüfer sequence: values must be between 0 and {}, got {v}",
                n - 1
            ));
        }
        degree[v as usize] += 1;
    }
    let mut edges = Vec::with_capacity(n - 1);
    let mut index = (0..n).find(|&k| degree[k] == 1).unwrap();
    let mut u = index;
    for &v in &sequence {
        let v = v as usize;
        edges.push((u, v));
        degree[u] = 0;
        degree[v] -= 1;
        if v < index && degree[v] == 1 {
            u = v;
        } else {
            index = (index + 1..n).find(|&k| degree[k] == 1).unwrap();
            u = index;
        }
    }
    degree[u] = 0;
    let last: Vec<usize> = (0..n).filter(|&k| degree[k] == 1).collect();
    edges.push((u, last[0]));
    Ok(edges)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recursive contraction that `max_branching` replaced, which rebuilt the whole graph
    /// every round
    fn reference(n: usize, edges: &[(usize, usize, W)]) -> Vec<usize> {
        // Heaviest positive in-edge of every node
        let mut best: Vec<Option<usize>> = vec![None; n];
        for (i, &(u, v, w)) in edges.iter().enumerate() {
            if u == v || !w.positive() {
                continue;
            }
            match best[v] {
                Some(j) if edges[j].2.cmp(&w) != Ordering::Less => {}
                _ => best[v] = Some(i),
            }
        }

        // Cycles of the chosen in-edges (each node has at most one, so each is a simple cycle)
        let mut state = vec![0u8; n]; // 0 new, 1 on the current walk, 2 done
        let mut cycle_of = vec![usize::MAX; n];
        let mut cycles: Vec<Vec<usize>> = Vec::new();
        for start in 0..n {
            let mut walk = Vec::new();
            let mut x = start;
            while state[x] == 0 {
                state[x] = 1;
                walk.push(x);
                match best[x] {
                    Some(e) => x = edges[e].0,
                    None => break,
                }
            }
            if state[x] == 1 && best[x].is_some() && walk.contains(&x) {
                let pos = walk.iter().position(|&y| y == x).unwrap();
                let cycle: Vec<usize> = walk[pos..].to_vec();
                for &y in &cycle {
                    cycle_of[y] = cycles.len();
                }
                cycles.push(cycle);
            }
            for y in walk {
                state[y] = 2;
            }
        }
        if cycles.is_empty() {
            return best.into_iter().flatten().collect();
        }

        // Contract every cycle into one node
        let mut comp = vec![usize::MAX; n];
        let mut m = cycles.len();
        for (c, cycle) in cycles.iter().enumerate() {
            for &y in cycle {
                comp[y] = c;
            }
        }
        for x in 0..n {
            if comp[x] == usize::MAX {
                comp[x] = m;
                m += 1;
            }
        }
        let min_edge: Vec<usize> = cycles
            .iter()
            .map(|cycle| {
                let mut pick = best[cycle[0]].unwrap();
                for &y in &cycle[1..] {
                    let e = best[y].unwrap();
                    if edges[e].2.cmp(&edges[pick].2) == Ordering::Less {
                        pick = e;
                    }
                }
                pick
            })
            .collect();
        let mut sub_edges = Vec::new();
        let mut origin = Vec::new();
        for (i, &(u, v, w)) in edges.iter().enumerate() {
            let (cu, cv) = (comp[u], comp[v]);
            if cu == cv {
                continue;
            }
            let w2 = match cycle_of[v] {
                usize::MAX => w,
                c => w.shift(edges[best[v].unwrap()].2, edges[min_edge[c]].2),
            };
            sub_edges.push((cu, cv, w2));
            origin.push(i);
        }

        let chosen: Vec<usize> = reference(m, &sub_edges)
            .into_iter()
            .map(|j| origin[j])
            .collect();
        let mut entered: Vec<Option<usize>> = vec![None; cycles.len()];
        for &e in &chosen {
            let v = edges[e].1;
            if cycle_of[v] != usize::MAX {
                entered[cycle_of[v]] = Some(v);
            }
        }
        let mut result = chosen;
        for (c, cycle) in cycles.iter().enumerate() {
            let drop = match entered[c] {
                Some(v) => best[v].unwrap(),
                None => min_edge[c],
            };
            result.extend(
                cycle
                    .iter()
                    .map(|&y| best[y].unwrap())
                    .filter(|&e| e != drop),
            );
        }
        result
    }

    #[test]
    fn max_branching_matches_full_contraction() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for round in 0..3000 {
            let n = rng.gen_range(1..14);
            let m = rng.gen_range(0..40);
            let floats = round % 3 == 0;
            let edges: Vec<(usize, usize, W)> = (0..m)
                .map(|_| {
                    let w = if floats {
                        match rng.gen_range(0..20) {
                            0 => f64::INFINITY,
                            1 => f64::NEG_INFINITY,
                            2 => 1e-17,
                            _ => rng.gen_range(-3.0..5.0),
                        }
                    } else {
                        rng.gen_range(-2..5) as f64
                    };
                    let f = (rng.gen_range(0..6) == 0) as i64;
                    let k = (round % 2) as i64;
                    (rng.gen_range(0..n), rng.gen_range(0..n), W { f, k, w })
                })
                .collect();
            let mut expected = reference(n, &edges);
            expected.sort_unstable();
            assert_eq!(max_branching(n, &edges), expected, "round {round}");
        }
    }

    #[test]
    fn max_branching_matches_on_long_contractions() {
        // A path with random chords and tied weights contracts about n / 3 times
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for n in [50, 200, 600] {
            for sign in [1.0, -1.0] {
                let mut edges: Vec<(usize, usize, W)> = Vec::new();
                for i in 0..n {
                    let (u, v) = if i + 1 < n {
                        (i, i + 1)
                    } else {
                        (rng.gen_range(0..n), rng.gen_range(0..n))
                    };
                    for (a, b) in [(u, v), (rng.gen_range(0..n), rng.gen_range(0..n))] {
                        let w = sign * (1 + (a * 31 + b) % 5) as f64;
                        edges.push((a, b, W { f: 0, k: 1, w }));
                    }
                }
                let mut expected = reference(n, &edges);
                expected.sort_unstable();
                assert_eq!(max_branching(n, &edges), expected, "n {n}");
                let heaps =
                    Heaps::new(n, &edges).and_then(|mut h| contract_rounds(n, &edges, &mut h));
                assert_eq!(heaps, Some(expected), "n {n}");
            }
        }
    }

    #[test]
    fn heaps_choose_as_lists_do() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for round in 0..3000 {
            let n = rng.gen_range(1..30);
            let m = rng.gen_range(0..90);
            let top = [3, 6, 1000][round % 3];
            let edges: Vec<(usize, usize, W)> = (0..m)
                .map(|_| {
                    let w = rng.gen_range(-top..top + 4) as f64;
                    let f = (rng.gen_range(0..6) == 0) as i64;
                    let k = (round % 2) as i64;
                    (rng.gen_range(0..n), rng.gen_range(0..n), W { f, k, w })
                })
                .collect();
            let lists = contract_rounds(n, &edges, &mut Lists::new(n, &edges));
            let heaps = Heaps::new(n, &edges).and_then(|mut h| contract_rounds(n, &edges, &mut h));
            assert!(heaps.is_some(), "round {round}");
            assert_eq!(heaps, lists, "round {round}");
        }
    }

    #[test]
    fn heaps_hand_over_to_lists_near_2_to_the_53() {
        // A 3-cycle of large weights entered by a small edge: reweighting it would pass 2^53
        let big = (1i64 << 52) as f64;
        let w = |w: f64| W { f: 0, k: 1, w };
        let edges = vec![
            (0, 1, w(big)),
            (1, 2, w(big)),
            (2, 0, w(-big)),
            (3, 0, w(-big)),
            (0, 3, w(1.0)),
        ];
        let heaps = Heaps::new(4, &edges).and_then(|mut h| contract_rounds(4, &edges, &mut h));
        assert_eq!(heaps, None);
        let mut expected = reference(4, &edges);
        expected.sort_unstable();
        assert_eq!(max_branching(4, &edges), expected);
        // Non-integer weights go to the lists from the start
        assert!(Heaps::new(2, &[(0, 1, w(0.5))]).is_none());
        assert!(Heaps::new(2, &[(0, 1, w(f64::INFINITY))]).is_none());
    }
}
