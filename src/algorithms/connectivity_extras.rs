//! Connectivity and structure extras: chain decompositions, dominator trees and dominance
//! frontiers, k-edge-connected components and subgraphs, average node connectivity,
//! small-world reference graphs and coefficients, negative cycle detection, and the
//! community-aware link prediction scores.

use crate::algorithms::approximation::Dinic;
use crate::graph::{Edge, Graph, Node, UnitFlow};
use crate::utils::Seed;
use pyo3::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

fn sorted_ids(graph: &Graph) -> (Vec<u64>, FxHashMap<u64, usize>) {
    let mut ids = graph.get_node_ids();
    ids.sort_unstable();
    let idx = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    (ids, idx)
}

fn value_err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(pyo3::exceptions::PyValueError::new_err(msg.into()))
}

fn edges_by_id(graph: &Graph) -> Vec<&Edge> {
    let mut edges: Vec<&Edge> = graph.get_edges_internal().iter().collect();
    edges.sort_unstable_by_key(|e| e.id);
    edges
}

/// Simple undirected adjacency in first-seen (edge ID) order, like a NetworkX `Graph` built by
/// adding the edges in ID order. Self-loops are kept once when `loops`.
fn simple_adjacency(graph: &Graph, idx: &FxHashMap<u64, usize>, loops: bool) -> Vec<Vec<usize>> {
    let n = idx.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut seen: FxHashSet<(usize, usize)> = FxHashSet::default();
    for e in edges_by_id(graph) {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        if a == b && !loops {
            continue;
        }
        if !seen.insert((a.min(b), a.max(b))) {
            continue;
        }
        adj[a].push(b);
        if a != b {
            adj[b].push(a);
        }
    }
    adj
}

// ---------------------------------------------------------------------------------------------
// Chain decomposition
// ---------------------------------------------------------------------------------------------

/// Schmidt's chain decomposition, following NetworkX's DFS conventions. Returns chains as
/// lists of `(u, v)` node ID pairs.
#[pyfunction]
#[pyo3(signature = (graph, root=None))]
pub fn chain_decomposition(graph: &Graph, root: Option<u64>) -> PyResult<Vec<Vec<(u64, u64)>>> {
    if graph.is_directed() {
        return value_err("chain_decomposition() requires an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let adj = simple_adjacency(graph, &idx, true);
    let starts: Vec<usize> = match root {
        Some(r) => match idx.get(&r) {
            Some(&i) => vec![i],
            None => return value_err(format!("Root node {r} does not exist")),
        },
        None => (0..n).collect(),
    };
    // DFS cycle forest: parent pointers and nontree out-edges (ancestor -> descendant)
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut in_h = vec![false; n];
    let mut h_out: Vec<Vec<usize>> = vec![Vec::new(); n]; // nontree successors, in insertion order
    let mut h_has: FxHashSet<(usize, usize)> = FxHashSet::default(); // all H edges (tree + nontree)
    let mut order = Vec::new();
    let mut visited = vec![false; n];
    for &s in &starts {
        if visited[s] {
            continue;
        }
        visited[s] = true;
        in_h[s] = true;
        order.push(s);
        let mut stack: Vec<(usize, usize)> = vec![(s, 0)];
        while let Some(&mut (u, ref mut k)) = stack.last_mut() {
            if *k < adj[u].len() {
                let v = adj[u][*k];
                *k += 1;
                if visited[v] {
                    // nontree edge seen from u: H gets v -> u unless u -> v... mirrors NetworkX's
                    // `elif d == "nontree" and v not in H[u]`
                    if !h_has.contains(&(u, v)) {
                        h_has.insert((v, u));
                        h_out[v].push(u);
                    }
                } else {
                    visited[v] = true;
                    in_h[v] = true;
                    parent[v] = Some(u);
                    h_has.insert((v, u));
                    order.push(v);
                    stack.push((v, 0));
                }
            } else {
                stack.pop();
            }
        }
    }
    let mut seen = vec![false; n];
    let mut chains = Vec::new();
    for &u in &order {
        seen[u] = true;
        for &v0 in &h_out[u] {
            let mut chain = Vec::new();
            let (mut a, mut b) = (u, v0);
            while !seen[b] {
                chain.push((ids[a], ids[b]));
                seen[b] = true;
                a = b;
                b = parent[b].expect("chain reached a root");
            }
            chain.push((ids[a], ids[b]));
            chains.push(chain);
        }
    }
    let _ = in_h;
    Ok(chains)
}

// ---------------------------------------------------------------------------------------------
// Dominators
// ---------------------------------------------------------------------------------------------

/// Immediate dominators from `start` (Cooper, Harvey and Kennedy), as `(node, idom)` pairs for
/// every node reachable from `start` (the start maps to itself), plus dominance frontiers.
#[pyfunction]
pub fn dominators(graph: &Graph, start: u64) -> PyResult<(Vec<(u64, u64)>, Vec<(u64, Vec<u64>)>)> {
    if !graph.is_directed() {
        return value_err("dominators require a directed graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let Some(&s) = idx.get(&start) else {
        return value_err(format!("Start node {start} does not exist"));
    };
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in edges_by_id(graph) {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        if !succ[a].contains(&b) {
            succ[a].push(b);
            pred[b].push(a);
        }
    }
    // DFS postorder from s
    let mut post = Vec::new();
    let mut seen = vec![false; n];
    seen[s] = true;
    let mut stack = vec![(s, 0usize)];
    while let Some(&mut (u, ref mut k)) = stack.last_mut() {
        if *k < succ[u].len() {
            let v = succ[u][*k];
            *k += 1;
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u);
            stack.pop();
        }
    }
    let mut dfn = vec![usize::MAX; n];
    for (i, &u) in post.iter().enumerate() {
        dfn[u] = i;
    }
    let mut idom = vec![usize::MAX; n];
    idom[s] = s;
    let order: Vec<usize> = post.iter().rev().skip(1).copied().collect();
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while dfn[a] < dfn[b] {
                a = idom[a];
            }
            while dfn[a] > dfn[b] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &order {
            let mut new = usize::MAX;
            for &p in &pred[u] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    intersect(p, new, &idom)
                };
            }
            if new != usize::MAX && idom[u] != new {
                idom[u] = new;
                changed = true;
            }
        }
    }
    let reach: Vec<usize> = (0..n).filter(|&u| idom[u] != usize::MAX).collect();
    let mut df: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &reach {
        let preds: Vec<usize> = pred[u]
            .iter()
            .copied()
            .filter(|&p| idom[p] != usize::MAX)
            .collect();
        // The start has no immediate dominator of its own, so an edge back into it is a join:
        // its walk climbs up to and including the start (the start is in its own frontier)
        if u == s || pred[u].len() >= 2 {
            for mut v in preds {
                while u == s || v != idom[u] {
                    if !df[v].contains(&u) {
                        df[v].push(u);
                    }
                    if v == s {
                        break;
                    }
                    v = idom[v];
                }
            }
        }
    }
    let idoms = reach.iter().map(|&u| (ids[u], ids[idom[u]])).collect();
    let fronts = reach
        .iter()
        .map(|&u| {
            let mut f: Vec<u64> = df[u].iter().map(|&v| ids[v]).collect();
            f.sort_unstable();
            (ids[u], f)
        })
        .collect();
    Ok((idoms, fronts))
}

// ---------------------------------------------------------------------------------------------
// k-edge-connectivity
// ---------------------------------------------------------------------------------------------

/// The classes of nodes with pairwise local edge connectivity at least `k`, found the way
/// Gomory and Hu build their tree, but only as far as `k`. A test between two nodes of the same
/// part either finds `k` edge-disjoint paths and merges them, or a minimum cut of fewer than `k`
/// edges, which splits the part in two: each half keeps a dummy node standing for the other,
/// with the cut edges, and connectivity between the nodes of a half is unchanged (Gomory and
/// Hu's lemma). A dummy has fewer than `k` edges, so searches through it stay cheap.
///
/// Augmenting paths are found by two searches, out of the source and into the sink, taking one
/// arc each in turn: a short path is found in about the time it takes to search near its ends,
/// and when there is no path, the search that runs out first has explored the smaller side of
/// the cut, which is the one split off. Tests run on the edges first (each is tested at most
/// once: a merge or a split removes it), then on the nodes of a part that are joined only
/// through dummies. Once every part is a single class, the parts and splits form a Gomory-Hu
/// tree with its edges of `k` or more contracted, so the smallest split is the smallest cut of
/// the graph, if it is below `k`.
struct CutTree {
    k: i64,
    /// The smallest split so far, or `k`
    smallest: i64,
    /// Endpoints of each edge; arc `2 * e + i` runs from `ends[e][i]` to `ends[e][1 - i]`
    ends: Vec<[usize; 2]>,
    weight: Vec<i64>,
    /// Residual capacity of each arc
    cap: Vec<i64>,
    /// Arcs out of each node, and the place of each arc in its list
    adj: Vec<Vec<usize>>,
    place: Vec<usize>,
    real: Vec<bool>,
    /// Union-find over the nodes: a merged node points at the node it was merged into
    merged_into: Vec<usize>,
    part: Vec<usize>,
    parts: usize,
    // Search scratch: a stamp per search, and per direction, the stamp and arc each node was
    // reached by
    stamp: usize,
    seen: [Vec<usize>; 2],
    via: [Vec<usize>; 2],
    queue: [Vec<usize>; 2],
    /// Edges whose capacities the current test changed
    touched: Vec<usize>,
}

/// How a test between two nodes ended
enum Test {
    Merged,
    /// Split off the nodes of the smaller side, now part `.1`
    Split(Vec<usize>, usize),
}

impl CutTree {
    fn new(n: usize, edges: &[(usize, usize, i64)], k: i64) -> Self {
        let mut tree = CutTree {
            k,
            smallest: k,
            ends: Vec::new(),
            weight: Vec::new(),
            cap: Vec::new(),
            adj: Vec::new(),
            place: Vec::new(),
            real: Vec::new(),
            merged_into: Vec::new(),
            part: Vec::new(),
            parts: 1,
            stamp: 0,
            seen: [Vec::new(), Vec::new()],
            via: [Vec::new(), Vec::new()],
            queue: [Vec::new(), Vec::new()],
            touched: Vec::new(),
        };
        for _ in 0..n {
            tree.add_node(true, 0);
        }
        for &(a, b, c) in edges {
            tree.add_edge(a, b, c);
        }
        tree
    }

    fn add_node(&mut self, real: bool, part: usize) -> usize {
        let v = self.adj.len();
        self.adj.push(Vec::new());
        self.real.push(real);
        self.merged_into.push(v);
        self.part.push(part);
        for side in 0..2 {
            self.seen[side].push(0);
            self.via[side].push(usize::MAX);
        }
        v
    }

    fn add_edge(&mut self, a: usize, b: usize, c: i64) {
        let e = self.ends.len();
        self.ends.push([a, b]);
        self.weight.push(c);
        self.cap.extend([c, c]);
        self.place.extend([0, 0]);
        self.attach(2 * e, a);
        self.attach(2 * e + 1, b);
    }

    fn head(&self, arc: usize) -> usize {
        self.ends[arc / 2][1 - arc % 2]
    }

    /// Makes `v` the tail of `arc` and adds the arc to its list
    fn attach(&mut self, arc: usize, v: usize) {
        self.ends[arc / 2][arc % 2] = v;
        self.place[arc] = self.adj[v].len();
        self.adj[v].push(arc);
    }

    /// Takes `arc` out of its tail's list
    fn detach(&mut self, arc: usize) {
        let v = self.ends[arc / 2][arc % 2];
        let i = self.place[arc];
        self.adj[v].swap_remove(i);
        if let Some(&moved) = self.adj[v].get(i) {
            self.place[moved] = i;
        }
    }

    fn alive(&self, v: usize) -> bool {
        self.real[v] && self.merged_into[v] == v
    }

    /// Pushes flow along one path from `s` to `t` and returns the amount, or returns the nodes
    /// reached by a search that ran out (`s`'s side if the first, `t`'s if the second).
    fn augment(&mut self, s: usize, t: usize) -> Result<i64, Vec<usize>> {
        self.stamp += 1;
        let stamp = self.stamp;
        for (side, v) in [(0, s), (1, t)] {
            self.queue[side].clear();
            self.queue[side].push(v);
            self.seen[side][v] = stamp;
            self.via[side][v] = usize::MAX;
        }
        let (mut next, mut arc_at) = ([0usize; 2], [0usize; 2]);
        let mut side = 0;
        loop {
            let Some(&v) = self.queue[side].get(next[side]) else {
                return Err(std::mem::take(&mut self.queue[side]));
            };
            let Some(&a) = self.adj[v].get(arc_at[side]) else {
                next[side] += 1;
                arc_at[side] = 0;
                continue;
            };
            arc_at[side] += 1;
            // Out of `s` along arcs with room; into `t` along arcs whose reverse has room
            if self.cap[a ^ side] > 0 {
                let w = self.head(a);
                if self.seen[1 - side][w] == stamp {
                    let (from, to, arc) = if side == 0 { (v, w, a) } else { (w, v, a ^ 1) };
                    return Ok(self.push_flow(s, t, from, to, arc));
                }
                if self.seen[side][w] != stamp {
                    self.seen[side][w] = stamp;
                    self.via[side][w] = a;
                    self.queue[side].push(w);
                }
            }
            side = 1 - side;
        }
    }

    /// Pushes flow along `s` ... `from`, `arc` to `to`, ... `t`, with the two halves taken from
    /// the searches' `via` arcs.
    fn push_flow(&mut self, s: usize, t: usize, from: usize, to: usize, arc: usize) -> i64 {
        let mut path = vec![arc];
        let mut v = from;
        while v != s {
            let a = self.via[0][v];
            path.push(a);
            v = self.ends[a / 2][a % 2];
        }
        let mut v = to;
        while v != t {
            let a = self.via[1][v];
            path.push(a ^ 1);
            v = self.ends[a / 2][a % 2];
        }
        let amount = path.iter().map(|&a| self.cap[a]).min().unwrap_or(0);
        for &a in &path {
            self.cap[a] -= amount;
            self.cap[a ^ 1] += amount;
            self.touched.push(a / 2);
        }
        amount
    }

    fn test(&mut self, s: usize, t: usize) -> Test {
        let mut flow = 0;
        let closed = loop {
            if flow >= self.k {
                break None;
            }
            match self.augment(s, t) {
                Ok(amount) => flow += amount,
                Err(side) => break Some(side),
            }
        };
        for e in std::mem::take(&mut self.touched) {
            self.cap[2 * e] = self.weight[e];
            self.cap[2 * e + 1] = self.weight[e];
        }
        match closed {
            None => {
                self.merge(s, t);
                Test::Merged
            }
            Some(side) => {
                self.smallest = self.smallest.min(flow);
                let p = self.split(&side);
                Test::Split(side, p)
            }
        }
    }

    /// Merges the node with fewer arcs into the other; the edges between them are dropped
    fn merge(&mut self, a: usize, b: usize) {
        let (keep, gone) = if self.adj[a].len() >= self.adj[b].len() {
            (a, b)
        } else {
            (b, a)
        };
        for arc in std::mem::take(&mut self.adj[gone]) {
            if self.head(arc) == keep {
                self.detach(arc ^ 1);
            } else {
                self.attach(arc, keep);
            }
        }
        self.merged_into[gone] = keep;
    }

    /// Moves `side` to a new part; its cut edges now end at a dummy there, and a second dummy
    /// takes its place in the old part. Returns the new part.
    fn split(&mut self, side: &[usize]) -> usize {
        let old = self.part[side[0]];
        let new = self.parts;
        self.parts += 1;
        for &v in side {
            self.part[v] = new;
        }
        let inside = self.add_node(false, new);
        let outside = self.add_node(false, old);
        for &v in side {
            let mut i = 0;
            while let Some(&a) = self.adj[v].get(i) {
                i += 1;
                let w = self.head(a);
                if self.part[w] != new {
                    self.detach(a ^ 1);
                    self.attach(a ^ 1, inside);
                    self.add_edge(outside, w, self.weight[a / 2]);
                }
            }
        }
        new
    }

    /// The final node of every node `0..n`, one per class
    fn classes(mut self, n: usize) -> Vec<usize> {
        self.settle();
        (0..n)
            .map(|v| {
                let mut r = v;
                while self.merged_into[r] != r {
                    r = self.merged_into[r];
                }
                r
            })
            .collect()
    }

    /// The edges in the order a breadth-first search meets them. Tested in this order, each node
    /// is mostly tested against the class grown around the search's start, whose many arcs
    /// end the search out of the node soon after it begins.
    fn edges_by_search(&self) -> Vec<usize> {
        let n = self.adj.len();
        let mut listed = vec![false; self.ends.len()];
        let mut reached = vec![false; n];
        let mut order = Vec::with_capacity(self.ends.len());
        let mut queue = Vec::with_capacity(n);
        for start in 0..n {
            if reached[start] {
                continue;
            }
            reached[start] = true;
            queue.clear();
            queue.push(start);
            let mut i = 0;
            while let Some(&v) = queue.get(i) {
                i += 1;
                for &a in &self.adj[v] {
                    if !listed[a / 2] {
                        listed[a / 2] = true;
                        order.push(a / 2);
                    }
                    let w = self.head(a);
                    if !reached[w] {
                        reached[w] = true;
                        queue.push(w);
                    }
                }
            }
        }
        order
    }

    /// The edge connectivity of the graph, or `k` if it is at least that
    fn smallest_cut(mut self) -> i64 {
        self.settle();
        self.smallest
    }

    /// Tests pairs until every part is a single class
    fn settle(&mut self) {
        for e in self.edges_by_search() {
            let [a, b] = self.ends[e];
            if a != b && self.alive(a) && self.alive(b) {
                self.test(a, b);
            }
        }
        let mut lists: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for v in 0..self.adj.len() {
            if self.alive(v) {
                lists.entry(self.part[v]).or_default().push(v);
            }
        }
        let mut todo: Vec<(usize, Vec<usize>)> = lists.into_iter().collect();
        while let Some((p, mut list)) = todo.pop() {
            let pick = |tree: &Self, list: &mut Vec<usize>| {
                while let Some(v) = list.pop() {
                    if tree.alive(v) && tree.part[v] == p {
                        return Some(v);
                    }
                }
                None
            };
            let (Some(s), Some(t)) = (pick(self, &mut list), pick(self, &mut list)) else {
                continue;
            };
            match self.test(s, t) {
                Test::Merged => list.push(if self.alive(s) { s } else { t }),
                Test::Split(side, q) => {
                    list.push(if self.part[s] == p { s } else { t });
                    let moved = side.into_iter().filter(|&v| self.alive(v)).collect();
                    todo.push((q, moved));
                }
            }
            todo.push((p, list));
        }
    }
}

fn find_root(root: &mut [usize], mut x: usize) -> usize {
    while root[x] != x {
        root[x] = root[root[x]];
        x = root[x];
    }
    x
}

/// Parallel edges summed into one, self-loops dropped, each as `(lower, higher, multiplicity)`.
fn merge_parallel(mut edges: Vec<(usize, usize, i64)>) -> Vec<(usize, usize, i64)> {
    edges.retain(|e| e.0 != e.1);
    for e in edges.iter_mut() {
        if e.0 > e.1 {
            (e.0, e.1) = (e.1, e.0);
        }
    }
    edges.sort_unstable();
    let mut out: Vec<(usize, usize, i64)> = Vec::with_capacity(edges.len());
    for (a, b, c) in edges {
        match out.last_mut() {
            Some(last) if (last.0, last.1) == (a, b) => last.2 += c,
            _ => out.push((a, b, c)),
        }
    }
    out
}

/// Merges nodes of the multigraph on `0..n` (`edges` as `(a, b, multiplicity)`) that have local
/// edge connectivity at least `k`, as far as rounds of maximum-adjacency orderings find them
/// (Nagamochi and Ibaraki, 1992): when scanning `x` raises the number of edges from the scanned
/// nodes to `y` to `k` or more, `x` and `y` are joined by that many edge-disjoint paths, and so
/// are the last two nodes of the ordering if the last one has `k` or more edges. Merging such a
/// pair leaves every other pair's connectivity at least `k` or below `k` as it was (a cut of fewer
/// than `k` edges never separates the pair), so the classes are unchanged. Rounds go on until one
/// merges fewer than an eighth of the nodes. Returns the merged node of each node, numbered from
/// 0, their count and the merged multigraph.
///
/// With `lower`, `k` first drops to the fewest edges at any node in each round: those edges cut
/// off the nodes merged into it, and any smaller cut is still kept. The last node of an ordering
/// then has at least `k` edges, so every round merges.
fn merge_k_connected(
    n: usize,
    mut edges: Vec<(usize, usize, i64)>,
    k: &mut i64,
    lower: bool,
) -> (Vec<usize>, usize, Vec<(usize, usize, i64)>) {
    let mut of: Vec<usize> = (0..n).collect();
    let mut count = n;
    while count > 1 {
        let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); count];
        for &(a, b, c) in &edges {
            adj[a].push((b, c));
            adj[b].push((a, c));
        }
        let edges_at: Vec<i64> = adj.iter().map(|l| l.iter().map(|e| e.1).sum()).collect();
        if lower {
            *k = edges_at.iter().copied().fold(*k, i64::min);
        }
        let k = *k;
        let most = edges_at.iter().copied().max().unwrap_or(0);
        // Nodes waiting to be scanned, bucketed by their edges to the scanned ones; an entry is
        // stale once the node is scanned or has moved to a higher bucket
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); most as usize + 1];
        buckets[0] = (0..count).rev().collect();
        let mut attached = vec![0i64; count];
        let mut scanned = vec![false; count];
        let mut root: Vec<usize> = (0..count).collect();
        let (mut top, mut last, mut before_last) = (0usize, usize::MAX, usize::MAX);
        loop {
            let x = loop {
                match buckets[top].pop() {
                    Some(v) if !scanned[v] && attached[v] as usize == top => break Some(v),
                    Some(_) => {}
                    None if top == 0 => break None,
                    None => top -= 1,
                }
            };
            let Some(x) = x else { break };
            scanned[x] = true;
            (before_last, last) = (last, x);
            for &(y, c) in &adj[x] {
                if scanned[y] {
                    continue;
                }
                attached[y] += c;
                if attached[y] >= k {
                    let (rx, ry) = (find_root(&mut root, x), find_root(&mut root, y));
                    root[rx] = ry;
                }
                let at = attached[y] as usize;
                buckets[at].push(y);
                top = top.max(at);
            }
        }
        if before_last != usize::MAX && attached[last] >= k {
            let (rx, ry) = (
                find_root(&mut root, before_last),
                find_root(&mut root, last),
            );
            root[rx] = ry;
        }
        let mut number = vec![usize::MAX; count];
        let mut merged = 0;
        for v in 0..count {
            let r = find_root(&mut root, v);
            if number[r] == usize::MAX {
                number[r] = merged;
                merged += 1;
            }
            number[v] = number[r];
        }
        if merged == count {
            break;
        }
        for o in of.iter_mut() {
            *o = number[*o];
        }
        edges = merge_parallel(
            edges
                .into_iter()
                .map(|(a, b, c)| (number[a], number[b], c))
                .collect(),
        );
        // A round costs time linear in the multigraph, so stop once they stop shrinking it
        let slow = count - merged < count / 8;
        count = merged;
        if slow {
            break;
        }
    }
    (of, count, edges)
}

/// Groups of the nodes `0..n` (with `edges` as `(a, b)`, parallel edges repeated) whose pairwise
/// local edge connectivity is at least `k`: `merge_k_connected`, then a `CutTree` on what's left.
fn components_at(n: usize, edges: &[(usize, usize)], k: i64) -> Vec<Vec<usize>> {
    let edges = merge_parallel(edges.iter().map(|&(a, b)| (a, b, 1)).collect());
    let mut threshold = k;
    let (of, count, merged) = merge_k_connected(n, edges, &mut threshold, false);
    let class = CutTree::new(count, &merged, k).classes(count);
    let mut groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (v, &o) in of.iter().enumerate() {
        groups.entry(class[o]).or_default().push(v);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().collect();
    out.sort();
    out
}

/// The edge connectivity of the connected multigraph on `0..n` (`edges` as `(a, b)`, parallel
/// edges repeated, self-loops excluded), or `limit` if it is at least that: `merge_k_connected`
/// with the threshold lowered to the smallest cut seen, then a `CutTree` at that threshold.
pub(crate) fn multigraph_edge_connectivity(n: usize, edges: &[(usize, usize)], limit: i64) -> i64 {
    let mut edges = merge_parallel(edges.iter().map(|&(a, b)| (a, b, 1)).collect());
    let (mut count, mut k) = (n, limit);
    // Each pass can leave work for the other, so go on while they shrink the multigraph
    loop {
        let before = count;
        (count, edges) = contract_heavy(count, &edges, &mut k);
        if count < 2 {
            return k;
        }
        let (_, merged, rest) = merge_k_connected(count, edges, &mut k, true);
        (count, edges) = (merged, rest);
        if count < 2 {
            return k;
        }
        if before - count < before / 8 {
            break;
        }
    }
    let mut edges_at = vec![0i64; count];
    for &(a, b, c) in &edges {
        edges_at[a] += c;
        edges_at[b] += c;
    }
    k = edges_at.into_iter().fold(k, i64::min);
    CutTree::new(count, &edges, k).smallest_cut()
}

/// Contracts the edges of the multigraph on `0..n` that carry at least half the edges at one of
/// their ends (Padberg and Rinaldi's second test, 1990). If `uv` is such an edge for `u`, moving
/// `u` to `v`'s side of a cut between them doesn't make the cut larger, unless `u` was alone on
/// its side, a cut of `u`'s edges. So the smallest cut is the smaller of those edges and the
/// smallest cut after contracting `uv`. `k` drops to the edges at every node, including the
/// nodes formed. Returns the count of nodes left and their multigraph.
fn contract_heavy(
    n: usize,
    edges: &[(usize, usize, i64)],
    k: &mut i64,
) -> (usize, Vec<(usize, usize, i64)>) {
    let mut adj: Vec<FxHashMap<usize, i64>> = vec![FxHashMap::default(); n];
    for &(a, b, c) in edges {
        *adj[a].entry(b).or_default() += c;
        *adj[b].entry(a).or_default() += c;
    }
    let mut edges_at: Vec<i64> = adj.iter().map(|m| m.values().sum()).collect();
    *k = edges_at.iter().copied().fold(*k, i64::min);
    // At least the heaviest edge at each node: it only grows between exact recounts
    let mut top: Vec<i64> = adj
        .iter()
        .map(|m| m.values().copied().max().unwrap_or(0))
        .collect();
    let mut root: Vec<usize> = (0..n).collect();
    let mut pending: Vec<(usize, usize)> = edges.iter().map(|&(a, b, _)| (a, b)).collect();
    while let Some((a, b)) = pending.pop() {
        let (a, b) = (find_root(&mut root, a), find_root(&mut root, b));
        let Some(&w) = adj[a].get(&b) else { continue };
        if 2 * w < edges_at[a].min(edges_at[b]) {
            continue;
        }
        // Merge the node with fewer neighbors into the other
        let (keep, gone) = if adj[a].len() >= adj[b].len() {
            (a, b)
        } else {
            (b, a)
        };
        adj[keep].remove(&gone);
        let moved = std::mem::take(&mut adj[gone]);
        root[gone] = keep;
        let before = edges_at[keep];
        edges_at[keep] += edges_at[gone] - 2 * w;
        // (No edges left means `keep` is the whole graph, which is no cut)
        if edges_at[keep] > 0 {
            *k = (*k).min(edges_at[keep]);
        }
        for (x, c) in moved {
            if x == keep {
                continue;
            }
            adj[x].remove(&gone);
            *adj[x].entry(keep).or_default() += c;
            let sum = adj[keep].entry(x).or_default();
            *sum += c;
            top[keep] = top[keep].max(*sum);
            top[x] = top[x].max(*sum);
            pending.push((keep, x));
        }
        // With fewer edges at `keep`, edges whose weights didn't change may now carry half
        if edges_at[keep] < before && 2 * top[keep] >= edges_at[keep] {
            top[keep] = adj[keep].values().copied().max().unwrap_or(0);
            pending.extend(adj[keep].keys().map(|&x| (keep, x)));
        }
    }
    let mut number = vec![usize::MAX; n];
    let mut count = 0;
    for v in 0..n {
        if root[v] == v {
            number[v] = count;
            count += 1;
        }
    }
    let mut out = Vec::new();
    for (v, m) in adj.iter().enumerate() {
        for (&x, &c) in m {
            if v < x {
                out.push((number[v], number[x], c));
            }
        }
    }
    (count, merge_parallel(out))
}

/// Undirected adjacency with parallel edges repeated and self-loops dropped.
fn multi_adjacency(graph: &Graph, idx: &FxHashMap<u64, usize>) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); idx.len()];
    for e in graph.get_edges_internal() {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    adj
}

/// The 2-edge-connected pieces of the subgraph induced by `nodes` (the connected components
/// left after removing its bridges), each sorted. Parallel edges are never bridges.
fn two_edge_pieces(nodes: &[usize], adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = nodes.len();
    let pos: FxHashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    // (neighbor, edge number) at each node, by position in `nodes`
    let mut incident: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut count = 0;
    for (i, &u) in nodes.iter().enumerate() {
        for &w in &adj[u] {
            if let Some(&j) = pos.get(&w) {
                if i < j {
                    incident[i].push((j, count));
                    incident[j].push((i, count));
                    count += 1;
                }
            }
        }
    }
    // Tarjan's bridges, with an explicit stack of (node, edge it was reached by, next position)
    let mut bridge = vec![false; count];
    let (mut order, mut low) = (vec![usize::MAX; n], vec![0; n]);
    let mut time = 0;
    for start in 0..n {
        if order[start] != usize::MAX {
            continue;
        }
        order[start] = time;
        low[start] = time;
        time += 1;
        let mut stack = vec![(start, usize::MAX, 0usize)];
        while let Some(top) = stack.last_mut() {
            let (u, via) = (top.0, top.1);
            if let Some(&(w, e)) = incident[u].get(top.2) {
                top.2 += 1;
                if e == via {
                    continue;
                }
                if order[w] == usize::MAX {
                    order[w] = time;
                    low[w] = time;
                    time += 1;
                    stack.push((w, e, 0));
                } else {
                    low[u] = low[u].min(order[w]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[u]);
                    if low[u] > order[p] {
                        bridge[via] = true;
                    }
                }
            }
        }
    }
    let mut placed = vec![false; n];
    let mut out = Vec::new();
    for start in 0..n {
        if placed[start] {
            continue;
        }
        placed[start] = true;
        let (mut piece, mut stack) = (vec![nodes[start]], vec![start]);
        while let Some(u) = stack.pop() {
            for &(w, e) in &incident[u] {
                if !bridge[e] && !placed[w] {
                    placed[w] = true;
                    piece.push(nodes[w]);
                    stack.push(w);
                }
            }
        }
        piece.sort_unstable();
        out.push(piece);
    }
    out
}

/// `components_at` for `k` >= 3, on each 2-edge-connected piece of `nodes` separately. A path
/// between two nodes of a piece never leaves it (it would cross a bridge twice), so connectivity
/// within a piece is the same as within `nodes`, and nodes of different pieces have at most 1.
/// A piece that is k-edge-connected as a whole is a single class, which the dominating-set
/// search of `edge_connectivity` often finds quickly. In a piece with fewer than two nodes of `k` or more
/// edges, every node is a class of its own.
fn undirected_components_at(nodes: &[usize], adj: &[Vec<usize>], k: i64) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for piece in two_edge_pieces(nodes, adj) {
        if piece.len() < 2 {
            out.push(piece);
            continue;
        }
        let pos: FxHashMap<usize, usize> = piece.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut edges = Vec::new();
        for (i, &u) in piece.iter().enumerate() {
            for &w in &adj[u] {
                if let Some(&j) = pos.get(&w) {
                    if i < j {
                        edges.push((i, j));
                    }
                }
            }
        }
        let k_usize = usize::try_from(k).unwrap_or(usize::MAX);
        // Without the dominating-set search's answer, `components_at` finds a single class
        // about as fast as the fallback would
        if crate::graph::dominated_edge_connectivity(piece.len(), &edges, false, k_usize)
            .is_some_and(|found| found >= k_usize)
        {
            out.push(piece);
            continue;
        }
        // A node with fewer than `k` edges is a class of its own, and if at most one node is
        // left, so is that one
        let mut edges_at = vec![0usize; piece.len()];
        for &(i, j) in &edges {
            edges_at[i] += 1;
            edges_at[j] += 1;
        }
        if edges_at.iter().filter(|&&d| d >= k_usize).count() < 2 {
            out.extend(piece.into_iter().map(|v| vec![v]));
        } else {
            out.extend(
                components_at(piece.len(), &edges, k)
                    .into_iter()
                    .map(|g| g.into_iter().map(|i| piece[i]).collect::<Vec<_>>()),
            );
        }
    }
    out.sort();
    out
}

/// Directed arcs with multiplicity (parallel arcs repeat), self-loops dropped.
fn arc_list(graph: &Graph, idx: &FxHashMap<u64, usize>) -> Vec<(usize, usize)> {
    graph
        .get_edges_internal()
        .iter()
        .map(|e| (idx[&e.source], idx[&e.target]))
        .filter(|(a, b)| a != b)
        .collect()
}

/// Strongly connected components of nodes `0..n` joined by `arcs` (Kosaraju's algorithm, with
/// explicit stacks)
fn index_sccs(n: usize, arcs: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let (mut fwd, mut back) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for &(a, b) in arcs {
        fwd[a].push(b);
        back[b].push(a);
    }
    let mut finished = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![(start, 0usize)];
        while let Some(top) = stack.last_mut() {
            let u = top.0;
            if let Some(&v) = fwd[u].get(top.1) {
                top.1 += 1;
                if !seen[v] {
                    seen[v] = true;
                    stack.push((v, 0));
                }
            } else {
                finished.push(u);
                stack.pop();
            }
        }
    }
    let mut placed = vec![false; n];
    let mut out = Vec::new();
    for &start in finished.iter().rev() {
        if placed[start] {
            continue;
        }
        placed[start] = true;
        let (mut group, mut stack) = (vec![start], vec![start]);
        while let Some(u) = stack.pop() {
            for &v in &back[u] {
                if !placed[v] {
                    placed[v] = true;
                    group.push(v);
                    stack.push(v);
                }
            }
        }
        out.push(group);
    }
    out
}

/// Groups of `nodes` with pairwise local edge connectivity at least `k` in both directions,
/// counting only arcs inside `nodes`. Mutually connected nodes share a strongly connected
/// component, and every path between two nodes of a component stays inside it, so each
/// component is split on its own; a node with fewer than `k` arcs out of it or into it (within
/// its component) is a class of its own.
///
/// The rest start as one block per component, and a block is checked by passes along the arcs
/// and against them in turn. A pass takes the block's nodes one at a time, from a first node
/// that stays the same, each after a flow into it from the nodes taken before it (together).
/// If every flow reaches `k`, no cut of fewer than `k` arcs leaves the first node on the near
/// side and another node of the block on the far side; a pass the other way rules out the cuts
/// with the first node on the far side. A flow short of `k` comes with the sink's side of a
/// smallest cut, which no class crosses, so that side is split off every block and the pass
/// goes on without it. Once a pass splits nothing off, after one the other way, the block is a
/// class.
fn directed_components_at(nodes: &[usize], arcs: &[(usize, usize)], k: i64) -> Vec<Vec<usize>> {
    let m = nodes.len();
    let pos: FxHashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let local: Vec<(usize, usize)> = arcs
        .iter()
        .filter_map(|(a, b)| Some((*pos.get(a)?, *pos.get(b)?)))
        .collect();
    let mut component = vec![0usize; m];
    let sccs = index_sccs(m, &local);
    for (c, members) in sccs.iter().enumerate() {
        for &v in members {
            component[v] = c;
        }
    }
    // `nets[0]` has the arcs and `nets[1]` the arcs reversed
    let mut nets = [UnitFlow::new(m), UnitFlow::new(m)];
    let (mut arcs_out, mut arcs_in) = (vec![0i64; m], vec![0i64; m]);
    for &(a, b) in &local {
        if component[a] == component[b] {
            nets[0].add_edge(a, b, false);
            nets[1].add_edge(b, a, false);
            arcs_out[a] += 1;
            arcs_in[b] += 1;
        }
    }

    // Each pass takes the nodes in breadth-first order through the component from its first
    // node, so that the nodes taken after one another are close and the flows' paths short
    const DONE: usize = usize::MAX;
    let mut out = Vec::new();
    let (mut rank, mut block_of) = (vec![[0usize; 2]; m], vec![DONE; m]);
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for members in &sccs {
        for (side, net) in nets.iter().enumerate() {
            for (r, v) in net.order_from(members[0]).into_iter().enumerate() {
                rank[v][side] = r;
            }
        }
        let mut block = Vec::new();
        for &v in members {
            if arcs_out[v] < k || arcs_in[v] < k {
                out.push(vec![nodes[v]]);
            } else {
                block_of[v] = blocks.len();
                block.push(v);
            }
        }
        if !block.is_empty() {
            blocks.push(block);
        }
    }

    let limit = usize::try_from(k).unwrap_or(usize::MAX);
    let mut taken = vec![false; m];
    let mut split_into: FxHashMap<usize, usize> = FxHashMap::default();
    let mut b = 0;
    while b < blocks.len() {
        let mut block = std::mem::take(&mut blocks[b]);
        block.retain(|&v| block_of[v] == b);
        let Some(&first) = block.iter().min_by_key(|&&v| rank[v][0]) else {
            b += 1;
            continue;
        };
        for pass in 0.. {
            let (side, before) = (pass % 2, block.len());
            let net = &mut nets[side];
            block.sort_unstable_by_key(|&v| (v != first, rank[v][side]));
            for &v in &block {
                if block_of[v] != b {
                    continue;
                }
                if v == first || net.set_to_sink_up_to(&taken, v, limit) >= limit {
                    taken[v] = true;
                    continue;
                }
                split_into.clear();
                for &w in net.sink_side() {
                    let old = block_of[w];
                    if old == DONE {
                        continue;
                    }
                    let new = *split_into.entry(old).or_insert_with(|| {
                        blocks.push(Vec::new());
                        blocks.len() - 1
                    });
                    block_of[w] = new;
                    blocks[new].push(w);
                }
            }
            block.retain(|&v| block_of[v] == b);
            for &v in &block {
                taken[v] = false;
            }
            if block.len() == 1 || (pass > 0 && block.len() == before) {
                break;
            }
        }
        for &v in &block {
            block_of[v] = DONE;
        }
        let mut group: Vec<usize> = block.into_iter().map(|v| nodes[v]).collect();
        group.sort_unstable();
        out.push(group);
        b += 1;
    }
    out.sort();
    out
}

/// Splits `group` into the nodes with `k` or more arcs both out of and into them from the
/// others kept (which holds every k-edge-connected subgraph of 2 or more nodes) and the rest.
/// `degree` is scratch space holding -1 outside calls.
fn directed_k_core(
    group: Vec<usize>,
    out_adj: &[Vec<usize>],
    in_adj: &[Vec<usize>],
    k: i64,
    degree: &mut [(i64, i64)],
) -> (Vec<usize>, Vec<usize>) {
    for &v in &group {
        degree[v] = (0, 0);
    }
    let kept = |degree: &[(i64, i64)], w: usize| degree[w].0 >= k && degree[w].1 >= k;
    for &v in &group {
        let count = |adj: &[Vec<usize>]| adj[v].iter().filter(|&&w| degree[w].0 >= 0).count();
        degree[v] = (count(out_adj) as i64, count(in_adj) as i64);
    }
    let mut peeled: Vec<usize> = group
        .iter()
        .copied()
        .filter(|&v| !kept(degree, v))
        .collect();
    let mut i = 0;
    while let Some(&v) = peeled.get(i) {
        i += 1;
        // v's arcs out are arcs into its out-neighbors, and the other way round
        for (adj, into) in [(out_adj, true), (in_adj, false)] {
            for &w in &adj[v] {
                if kept(degree, w) {
                    if into {
                        degree[w].1 -= 1;
                    } else {
                        degree[w].0 -= 1;
                    }
                    if !kept(degree, w) {
                        peeled.push(w);
                    }
                }
            }
        }
    }
    let core: Vec<usize> = group.iter().copied().filter(|&v| kept(degree, v)).collect();
    for &v in &group {
        degree[v] = (-1, -1);
    }
    (core, peeled)
}

/// The classes in linear time where they have a direct form: the strongly connected
/// components for `k` = 1 on a directed graph, and on an undirected one the connected
/// components, after removing the bridges for `k` = 2. Each class induces a subgraph that is
/// itself k-edge-connected, so these are also the k-edge-connected subgraphs. `None` otherwise.
fn linear_classes(
    graph: &Graph,
    idx: &FxHashMap<u64, usize>,
    k: i64,
) -> PyResult<Option<Vec<Vec<usize>>>> {
    let mut out: Vec<Vec<usize>> = if graph.is_directed() {
        if k != 1 {
            return Ok(None);
        }
        crate::algorithms::connectivity::strongly_connected_components(graph)
            .map_err(pyo3::exceptions::PyValueError::new_err)?
            .into_iter()
            .map(|c| c.iter().filter_map(|id| idx.get(id).copied()).collect())
            .collect()
    } else {
        if k > 2 {
            return Ok(None);
        }
        let bridges: FxHashSet<u64> = if k == 2 {
            crate::algorithms::bridges::find_bridges_undirected(graph)?
                .into_iter()
                .collect()
        } else {
            FxHashSet::default()
        };
        let mut root: Vec<usize> = (0..idx.len()).collect();
        fn find(root: &mut [usize], mut x: usize) -> usize {
            while root[x] != x {
                root[x] = root[root[x]];
                x = root[x];
            }
            x
        }
        for e in graph.get_edges_internal() {
            if bridges.contains(&e.id) {
                continue;
            }
            if let (Some(&a), Some(&b)) = (idx.get(&e.source), idx.get(&e.target)) {
                let (ra, rb) = (find(&mut root, a), find(&mut root, b));
                root[ra] = rb;
            }
        }
        let mut groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for v in 0..idx.len() {
            let r = find(&mut root, v);
            groups.entry(r).or_default().push(v);
        }
        groups.into_values().collect()
    };
    for g in out.iter_mut() {
        g.sort_unstable();
    }
    out.sort();
    Ok(Some(out))
}

/// Splits `group` into the nodes with `k` or more edges among the others kept (its k-core, which
/// holds every k-edge-connected subgraph of 2 or more nodes) and the rest. `degree` is scratch
/// space holding -1 outside calls.
fn k_core(
    group: Vec<usize>,
    adj: &[Vec<usize>],
    k: i64,
    degree: &mut [i64],
) -> (Vec<usize>, Vec<usize>) {
    for &v in &group {
        degree[v] = 0;
    }
    for &v in &group {
        degree[v] = adj[v].iter().filter(|&&w| degree[w] >= 0).count() as i64;
    }
    let mut peeled: Vec<usize> = group.iter().copied().filter(|&v| degree[v] < k).collect();
    let mut i = 0;
    while let Some(&v) = peeled.get(i) {
        i += 1;
        for &w in &adj[v] {
            if degree[w] >= k {
                degree[w] -= 1;
                if degree[w] < k {
                    peeled.push(w);
                }
            }
        }
    }
    let core: Vec<usize> = group.iter().copied().filter(|&v| degree[v] >= k).collect();
    for &v in &group {
        degree[v] = -1;
    }
    (core, peeled)
}

/// k-edge-connected components (`subgraphs=false`: pairwise local edge connectivity in the
/// whole graph at least `k`, both ways on directed graphs) or k-edge-connected subgraphs
/// (`subgraphs=true`: maximal induced subgraphs whose own edge connectivity is at least `k`).
#[pyfunction]
pub fn k_edge_components(graph: &Graph, k: i64, subgraphs: bool) -> PyResult<Vec<Vec<u64>>> {
    if k < 1 {
        return value_err("k must be at least 1");
    }
    let (ids, idx) = sorted_ids(graph);
    let to_ids = |groups: Vec<Vec<usize>>| -> Vec<Vec<u64>> {
        groups
            .into_iter()
            .map(|g| g.into_iter().map(|v| ids[v]).collect())
            .collect()
    };
    if let Some(classes) = linear_classes(graph, &idx, k)? {
        return Ok(to_ids(classes));
    }
    let all: Vec<usize> = (0..ids.len()).collect();
    let directed = graph.is_directed();
    let (arcs, adj) = if directed {
        (arc_list(graph, &idx), Vec::new())
    } else {
        (Vec::new(), multi_adjacency(graph, &idx))
    };
    let split = |nodes: &[usize]| {
        if directed {
            directed_components_at(nodes, &arcs, k)
        } else {
            undirected_components_at(nodes, &adj, k)
        }
    };
    let mut result = Vec::new();
    if !subgraphs {
        result = split(&all);
    } else {
        let (n, directed_n) = (ids.len(), if directed { ids.len() } else { 0 });
        let (mut out_adj, mut in_adj) =
            (vec![Vec::new(); directed_n], vec![Vec::new(); directed_n]);
        for &(a, b) in &arcs {
            out_adj[a].push(b);
            in_adj[b].push(a);
        }
        let mut degree = vec![-1i64; n - directed_n];
        let mut degrees = vec![(-1i64, -1i64); directed_n];
        let mut todo = vec![all];
        while let Some(group) = todo.pop() {
            let (group, peeled) = if directed {
                directed_k_core(group, &out_adj, &in_adj, k, &mut degrees)
            } else {
                k_core(group, &adj, k, &mut degree)
            };
            result.extend(peeled.into_iter().map(|v| vec![v]));
            if group.is_empty() {
                continue;
            }
            let parts = split(&group);
            if parts.len() == 1 {
                result.push(parts.into_iter().next().unwrap());
            } else {
                todo.extend(parts);
            }
        }
        result.sort();
    }
    Ok(to_ids(result))
}

/// Distinct arcs between different nodes (both orientations if undirected).
fn node_flow_arcs(graph: &Graph, idx: &FxHashMap<u64, usize>) -> Vec<(usize, usize)> {
    let directed = graph.is_directed();
    let mut arcs: FxHashSet<(usize, usize)> = FxHashSet::default();
    for e in graph.get_edges_internal() {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        if a != b {
            arcs.insert((a, b));
            if !directed {
                arcs.insert((b, a));
            }
        }
    }
    let mut arcs: Vec<(usize, usize)> = arcs.into_iter().collect();
    arcs.sort_unstable();
    arcs
}

/// The usual auxiliary network for local node connectivity, built once and reused for each
/// pair: node v is split into 2v in and 2v + 1 out with a unit arc, and an arc a -> b of the
/// graph is a unit arc from 2a + 1 to 2b.
pub(crate) struct SplitNetwork {
    net: Dinic,
    fresh: Vec<i64>,
}

impl SplitNetwork {
    pub(crate) fn new(n: usize, arcs: &[(usize, usize)]) -> Self {
        let mut net = Dinic::new(2 * n);
        for v in 0..n {
            net.add(2 * v, 2 * v + 1, 1, 0);
        }
        for &(a, b) in arcs {
            net.add(2 * a + 1, 2 * b, 1, 0);
        }
        let fresh = net.caps().to_vec();
        SplitNetwork { net, fresh }
    }

    /// The local node connectivity of `s` and `t` (the flow from s_out to t_in, as NetworkX:
    /// an arc between them counts as one path), or `limit` if it's at least that
    pub(crate) fn connectivity(&mut self, s: usize, t: usize, limit: i64) -> i64 {
        self.net.set_caps(&self.fresh);
        self.net.max_flow_up_to(2 * s + 1, 2 * t, limit).min(limit)
    }
}

/// The node connectivity of a simple undirected graph with sorted adjacency lists, from local
/// connectivities on its `split` network (Esfahanian and Hakimi 1984): with v a node of least
/// degree, a minimum cut that misses v separates it from a node not adjacent to it, and one
/// that holds v, being minimal, separates two of its neighbors, which aren't adjacent. That
/// takes fewer flows than Even's k + 1 sources, and each stops at the least value found yet.
pub(crate) fn undirected_node_connectivity(adj: &[Vec<usize>], split: &mut SplitNetwork) -> i64 {
    let n = adj.len();
    let Some(v) = (0..n).min_by_key(|&u| (adj[u].len(), u)) else {
        return 0;
    };
    let adjacent = |a: usize, b: usize| adj[a].binary_search(&b).is_ok();
    let mut k = adj[v].len() as i64;
    for w in 0..n {
        if k == 0 {
            return 0;
        }
        if w != v && !adjacent(v, w) {
            k = k.min(split.connectivity(v, w, k));
        }
    }
    for (i, &x) in adj[v].iter().enumerate() {
        for &y in &adj[v][i + 1..] {
            if !adjacent(x, y) {
                k = k.min(split.connectivity(x, y, k));
            }
        }
    }
    k
}

/// Average local node connectivity over all pairs (ordered pairs if directed), with the same
/// unit-capacity auxiliary network as NetworkX (adjacent pairs count their direct edge).
#[pyfunction]
pub fn average_node_connectivity(graph: &Graph) -> PyResult<f64> {
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let directed = graph.is_directed();
    let mut net = SplitNetwork::new(n, &node_flow_arcs(graph, &idx));
    let (mut num, mut den) = (0i64, 0i64);
    for s in 0..n {
        for t in 0..n {
            if s == t || (!directed && t < s) {
                continue;
            }
            num += net.connectivity(s, t, i64::MAX);
            den += 1;
        }
    }
    Ok(if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    })
}

/// Local node connectivity of every pair of `nodes` (all nodes if None): `(u, v, value)` for
/// unordered pairs if undirected, ordered pairs if directed.
#[pyfunction]
#[pyo3(signature = (graph, nodes=None))]
pub fn all_pairs_node_connectivity(
    graph: &Graph,
    nodes: Option<Vec<u64>>,
) -> PyResult<Vec<(u64, u64, i64)>> {
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let chosen: Vec<usize> = match nodes {
        None => (0..n).collect(),
        Some(list) => {
            let mut seen = FxHashSet::default();
            let mut out = Vec::new();
            for v in list {
                let i = *idx.get(&v).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!("Node {} does not exist", v))
                })?;
                if seen.insert(i) {
                    out.push(i);
                }
            }
            out
        }
    };
    let directed = graph.is_directed();
    let mut net = SplitNetwork::new(n, &node_flow_arcs(graph, &idx));
    let mut out = Vec::new();
    for (i, &s) in chosen.iter().enumerate() {
        for (j, &t) in chosen.iter().enumerate() {
            if i == j || (!directed && j < i) {
                continue;
            }
            out.push((ids[s], ids[t], net.connectivity(s, t, i64::MAX)));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// All minimum node cuts
// ---------------------------------------------------------------------------------------------

/// The network for the minimum x-v node separators of a simple undirected graph, from one node
/// x and for any v: node u is split as in `SplitNetwork`, but only the node arcs have unit
/// capacity (x's is unlimited), and x_out has an arc of no capacity to each u_in, which
/// `closest()` opens to join u to x or to force it onto x's side.
struct SeparatorNetwork {
    net: Dinic,
    fresh: Vec<i64>,
    x: usize,
    /// The index of the arc from x_out to node 0's in
    opens: usize,
}

impl SeparatorNetwork {
    /// The network of the graph `adj` with the edges `extra` added
    fn new(adj: &[Vec<usize>], extra: &[(usize, usize)], x: usize) -> Self {
        let n = adj.len();
        let inf = n as i64 + 1;
        let mut net = Dinic::new(2 * n);
        for u in 0..n {
            net.add(2 * u, 2 * u + 1, if u == x { inf } else { 1 }, 0);
        }
        let mut opens = n;
        for u in 0..n {
            for &w in &adj[u] {
                net.add(2 * u + 1, 2 * w, inf, 0);
                opens += 1;
            }
        }
        for &(a, b) in extra {
            net.add(2 * a + 1, 2 * b, inf, 0);
            net.add(2 * b + 1, 2 * a, inf, 0);
            opens += 2;
        }
        for u in 0..n {
            net.add(2 * x + 1, 2 * u, 0, 0);
        }
        let fresh = net.caps().to_vec();
        SeparatorNetwork {
            net,
            fresh,
            x,
            opens,
        }
    }

    /// The minimum x-v node separator closest to x, with an edge from x to every node in
    /// `joined` and every node in `forced` on x's side, if its size is `k`: `(separator, x's
    /// side)` as node indices.
    fn closest(
        &mut self,
        v: usize,
        joined: &[bool],
        forced: &[bool],
        k: i64,
    ) -> Option<(Vec<usize>, Vec<bool>)> {
        let n = joined.len();
        let inf = n as i64 + 1;
        self.net.set_caps(&self.fresh);
        for u in 0..n {
            if forced[u] {
                self.net.set_cap(u, inf);
            }
            if forced[u] || joined[u] {
                self.net.set_cap(self.opens + u, inf);
            }
        }
        let x = self.x;
        if self.net.max_flow_up_to(2 * x + 1, 2 * v, k + 1) != k {
            return None;
        }
        let side = self.net.source_side(2 * x + 1);
        let sep: Vec<usize> = (0..n)
            .filter(|&u| side[2 * u] && !side[2 * u + 1])
            .collect();
        let inside: Vec<bool> = (0..n).map(|u| side[2 * u + 1]).collect();
        Some((sep, inside))
    }
}

/// The node connectivity of a connected, simple undirected graph (sorted adjacency lists)
/// and every minimum node cut, as sorted lists of node indices. Complete graphs have none.
///
/// With X the k highest-degree nodes (Kanevsky 1993), every minimum cut is X itself or separates
/// some x in X from a node v not adjacent to x. The minimum x-v separators form a lattice: from
/// the one closest to x, forcing any of its nodes onto x's side and taking the closest
/// separator again reaches every other one. Once they are found, an edge from x to v keeps
/// every other minimum cut and does away with these (as in NetworkX), so each cut is found
/// for one pair only.
fn min_node_cuts(adj: &[Vec<usize>]) -> (i64, FxHashSet<Vec<usize>>) {
    let n = adj.len();
    let adjacent = |a: usize, b: usize| adj[a].binary_search(&b).is_ok();
    if (0..n).all(|u| adj[u].len() == n - 1) {
        return (n as i64 - 1, FxHashSet::default());
    }
    let arcs: Vec<(usize, usize)> = (0..n)
        .flat_map(|u| adj[u].iter().map(move |&w| (u, w)))
        .collect();
    let k = undirected_node_connectivity(adj, &mut SplitNetwork::new(n, &arcs));
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then(a.cmp(&b)));
    let x_set: Vec<usize> = by_degree[..k as usize].to_vec();
    let mut found: FxHashSet<Vec<usize>> = FxHashSet::default();
    let mut removed = vec![false; n];
    for &u in &x_set {
        removed[u] = true;
    }
    if !connected_without(adj, &removed) {
        let mut sep = x_set.clone();
        sep.sort_unstable();
        found.insert(sep);
    }
    let none = vec![false; n];
    let mut extra: Vec<(usize, usize)> = Vec::new();
    for &x in &x_set {
        let mut net = SeparatorNetwork::new(adj, &extra, x);
        // The nodes x is joined to, by an edge of the graph or one added
        let mut joined = vec![false; n];
        for &(a, b) in &extra {
            if a == x || b == x {
                joined[a + b - x] = true;
            }
        }
        let mut added = vec![false; n];
        for v in 0..n {
            if v == x || adjacent(x, v) || joined[v] {
                continue;
            }
            let mut visited: FxHashSet<Vec<usize>> = FxHashSet::default();
            let mut stack = Vec::new();
            if let Some(first) = net.closest(v, &added, &none, k) {
                stack.push(first);
            }
            while let Some((sep, inside)) = stack.pop() {
                if !visited.insert(sep.clone()) {
                    continue;
                }
                for &z in &sep {
                    let mut forced = inside.clone();
                    forced[z] = true;
                    if let Some(next) = net.closest(v, &added, &forced, k) {
                        if !visited.contains(&next.0) {
                            stack.push(next);
                        }
                    }
                }
                found.insert(sep);
            }
            added[v] = true;
            extra.push((x, v));
        }
    }
    (k, found)
}

/// Every minimum node cut (separator of size equal to the node connectivity) of a connected
/// undirected graph, as sorted lists of node IDs. Complete graphs have none.
/// See `min_node_cuts()` for the method.
#[pyfunction]
pub fn all_node_cuts(graph: &Graph) -> PyResult<Vec<Vec<u64>>> {
    if graph.is_directed() {
        return value_err("all_node_cuts() requires an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let adj = simple_adjacency(graph, &idx, false);
    let adj: Vec<Vec<usize>> = adj
        .into_iter()
        .map(|mut a| {
            a.sort_unstable();
            a.dedup();
            a
        })
        .collect();
    if n <= 1 {
        return Ok(Vec::new());
    }
    if !connected_without(&adj, &vec![false; n]) {
        return value_err("all_node_cuts() requires a connected graph");
    }
    let (_, found) = min_node_cuts(&adj);
    let mut cuts: Vec<Vec<usize>> = found.into_iter().collect();
    cuts.sort();
    Ok(cuts
        .into_iter()
        .map(|c| c.into_iter().map(|u| ids[u]).collect())
        .collect())
}

// ---------------------------------------------------------------------------------------------
// Cohesive blocks
// ---------------------------------------------------------------------------------------------

/// The cohesive blocks of the subgraph induced by `nodes` (node IDs of a connected part of the
/// graph), with edge directions ignored: `(blocks, cohesions, parents)`, parents first.
///
/// Follows Moody and White (as igraph does): a node set is split at each of its minimum node
/// cuts, and each piece, together with the cut, is searched in turn. A piece is a new block
/// when its connectivity exceeds that of the block it was found in, but it is split further
/// either way, since denser sets can hide behind a weaker one. A block more cohesive than
/// `level` has every node of degree above `level`, so each piece is first pruned to its
/// (level + 1)-core. Blocks inside an at least as cohesive block are dropped as not maximal.
pub fn cohesive_blocks_of(
    graph: &Graph,
    nodes: &[u64],
) -> (Vec<Vec<u64>>, Vec<usize>, Vec<Option<usize>>) {
    let (ids, idx) = sorted_ids(graph);
    let adj: Vec<Vec<usize>> = simple_adjacency(graph, &idx, false)
        .into_iter()
        .map(|mut a| {
            a.sort_unstable();
            a.dedup();
            a
        })
        .collect();
    let mut start: Vec<usize> = nodes.iter().map(|v| idx[v]).collect();
    start.sort_unstable();

    let mut found: Vec<(Vec<usize>, usize)> = Vec::new();
    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
    collect_cohesive_blocks(&adj, start, None, &mut found, &mut seen);

    // Parents first: lower cohesion, then larger blocks
    found.sort_by(|(a, ka), (b, kb)| {
        ka.cmp(kb)
            .then_with(|| b.len().cmp(&a.len()))
            .then_with(|| a.cmp(b))
    });
    let contains =
        |outer: &[usize], inner: &[usize]| inner.iter().all(|x| outer.binary_search(x).is_ok());
    let kept: Vec<&(Vec<usize>, usize)> = found
        .iter()
        .filter(|(block, k)| {
            !found
                .iter()
                .any(|(other, ko)| ko >= k && other.len() > block.len() && contains(other, block))
        })
        .collect();

    // Each block's parent is the most cohesive (then smallest) less cohesive block around it
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(kept.len());
    for (i, (block, k)) in kept.iter().map(|b| (&b.0, b.1)).enumerate() {
        let parent = (0..i)
            .filter(|&j| kept[j].1 < k && contains(&kept[j].0, block))
            .max_by(|&a, &b| {
                kept[a]
                    .1
                    .cmp(&kept[b].1)
                    .then_with(|| kept[b].0.len().cmp(&kept[a].0.len()))
            });
        parents.push(parent);
    }
    let blocks = kept
        .iter()
        .map(|(block, _)| block.iter().map(|&u| ids[u]).collect())
        .collect();
    let cohesions = kept.iter().map(|(_, k)| *k).collect();
    (blocks, cohesions, parents)
}

fn collect_cohesive_blocks(
    adj: &[Vec<usize>],
    nodes: Vec<usize>,
    parent_cohesion: Option<usize>,
    found: &mut Vec<(Vec<usize>, usize)>,
    seen: &mut FxHashSet<Vec<usize>>,
) {
    if !seen.insert(nodes.clone()) {
        return;
    }
    // The induced subgraph, on local indices
    let local: FxHashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &u)| (u, i)).collect();
    let sub: Vec<Vec<usize>> = nodes
        .iter()
        .map(|u| {
            adj[*u]
                .iter()
                .filter_map(|w| local.get(w).copied())
                .collect()
        })
        .collect();
    let n = sub.len();

    let mut pieces: Vec<Vec<usize>> = Vec::new();
    let k = if n <= 1 {
        0
    } else if !connected_without(&sub, &vec![false; n]) {
        // A piece plus its cut can be disconnected; look inside each part
        pieces.extend(components_without(&sub, &vec![false; n]));
        0
    } else {
        let (k, cuts) = min_node_cuts(&sub);
        for cut in cuts {
            let mut removed = vec![false; n];
            for &u in &cut {
                removed[u] = true;
            }
            for mut comp in components_without(&sub, &removed) {
                comp.extend(cut.iter().copied());
                pieces.push(comp);
            }
        }
        k as usize
    };

    let level = match parent_cohesion {
        Some(p) if k <= p => p,
        _ => {
            found.push((nodes.clone(), k));
            k
        }
    };

    // A set needs more than `level + 1` nodes to be more than `level`-connected
    for piece in pieces {
        if piece.len() <= level + 1 || piece.len() >= n {
            continue;
        }
        let mut removed = vec![true; n];
        for &u in &piece {
            removed[u] = false;
        }
        prune_to_core(&sub, &mut removed, level + 1);
        for part in components_without(&sub, &removed) {
            if part.len() > level + 1 {
                let mut next: Vec<usize> = part.into_iter().map(|u| nodes[u]).collect();
                next.sort_unstable();
                collect_cohesive_blocks(adj, next, Some(level), found, seen);
            }
        }
    }
}

/// Remove nodes with fewer than `k` neighbors among the rest until none is left (k-core).
fn prune_to_core(adj: &[Vec<usize>], removed: &mut [bool], k: usize) {
    let mut degree: Vec<usize> = (0..adj.len())
        .map(|u| adj[u].iter().filter(|&&w| !removed[w]).count())
        .collect();
    let mut stack: Vec<usize> = (0..adj.len())
        .filter(|&u| !removed[u] && degree[u] < k)
        .collect();
    for &u in &stack {
        removed[u] = true;
    }
    while let Some(u) = stack.pop() {
        for &w in &adj[u] {
            if !removed[w] {
                degree[w] -= 1;
                if degree[w] < k {
                    removed[w] = true;
                    stack.push(w);
                }
            }
        }
    }
}

/// The connected components of the nodes not in `removed`, as lists of indices.
fn components_without(adj: &[Vec<usize>], removed: &[bool]) -> Vec<Vec<usize>> {
    let mut seen = removed.to_vec();
    let mut out = Vec::new();
    for start in 0..adj.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut comp = vec![start];
        let mut i = 0;
        while i < comp.len() {
            for &w in &adj[comp[i]] {
                if !seen[w] {
                    seen[w] = true;
                    comp.push(w);
                }
            }
            i += 1;
        }
        out.push(comp);
    }
    out
}

/// Whether the nodes not in `removed` induce a connected graph (true when at most one is left).
fn connected_without(adj: &[Vec<usize>], removed: &[bool]) -> bool {
    let n = adj.len();
    let Some(start) = (0..n).find(|&u| !removed[u]) else {
        return true;
    };
    let mut seen = removed.to_vec();
    seen[start] = true;
    let mut queue = VecDeque::from([start]);
    while let Some(u) = queue.pop_front() {
        for &w in &adj[u] {
            if !seen[w] {
                seen[w] = true;
                queue.push_back(w);
            }
        }
    }
    seen.iter().all(|&s| s)
}

// ---------------------------------------------------------------------------------------------
// Small-world reference graphs and coefficients
// ---------------------------------------------------------------------------------------------

struct Simple {
    adj: Vec<FxHashSet<usize>>,
}

impl Simple {
    fn degree(&self, v: usize) -> usize {
        self.adj[v].len()
    }
    fn edges(&self) -> usize {
        self.adj.iter().map(|s| s.len()).sum::<usize>() / 2
    }
    fn connected(&self, a: usize, b: usize) -> bool {
        let mut seen = vec![false; self.adj.len()];
        seen[a] = true;
        let mut q = VecDeque::from([a]);
        while let Some(u) = q.pop_front() {
            if u == b {
                return true;
            }
            for &w in &self.adj[u] {
                if !seen[w] {
                    seen[w] = true;
                    q.push_back(w);
                }
            }
        }
        false
    }
    fn transitivity(&self) -> f64 {
        let (mut tri, mut triples) = (0usize, 0usize);
        for (u, nb) in self.adj.iter().enumerate() {
            let d = nb.len();
            triples += d * d.saturating_sub(1);
            for &v in nb {
                if v > u {
                    tri += nb
                        .iter()
                        .filter(|&&w| w > v && self.adj[v].contains(&w))
                        .count();
                }
            }
        }
        if triples == 0 {
            0.0
        } else {
            6.0 * tri as f64 / triples as f64
        }
    }
    fn average_clustering(&self) -> f64 {
        let n = self.adj.len();
        let mut total = 0.0;
        for nb in &self.adj {
            let d = nb.len();
            if d < 2 {
                continue;
            }
            let links = nb
                .iter()
                .map(|&v| {
                    nb.iter()
                        .filter(|&&w| w != v && self.adj[v].contains(&w))
                        .count()
                })
                .sum::<usize>();
            total += links as f64 / (d * (d - 1)) as f64;
        }
        total / n as f64
    }
    fn average_path_length(&self) -> PyResult<f64> {
        let n = self.adj.len();
        let mut total = 0usize;
        for s in 0..n {
            let mut dist = vec![usize::MAX; n];
            dist[s] = 0;
            let mut q = VecDeque::from([s]);
            while let Some(u) = q.pop_front() {
                for &w in &self.adj[u] {
                    if dist[w] == usize::MAX {
                        dist[w] = dist[u] + 1;
                        q.push_back(w);
                    }
                }
            }
            if dist.contains(&usize::MAX) {
                return value_err("the graph must be connected");
            }
            total += dist.iter().sum::<usize>();
        }
        Ok(total as f64 / (n * (n - 1)) as f64)
    }
}

fn simple_from(graph: &Graph) -> PyResult<(Vec<u64>, Simple)> {
    if graph.is_directed() {
        return value_err("small-world measures require an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let mut adj = vec![FxHashSet::default(); ids.len()];
    for e in graph.get_edges_internal() {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }
    let g = Simple { adj };
    if ids.len() < 4 {
        return value_err("the graph needs at least four nodes");
    }
    if g.edges() < 2 {
        return value_err("the graph needs at least two edges");
    }
    Ok((ids, g))
}

/// Degree-preserving rewiring by double edge swaps, as in NetworkX's `random_reference`
/// (`lattice=false`) and `lattice_reference` (`lattice=true`, only swaps that do not lengthen
/// the edges on a ring of the nodes in ID order).
fn rewire(
    g: &Simple,
    niter: usize,
    lattice: bool,
    connectivity: bool,
    rng: &mut ChaCha8Rng,
) -> Simple {
    let mut adj = g.adj.clone();
    let n = adj.len();
    let degrees: Vec<usize> = (0..n).map(|v| g.degree(v)).collect();
    let total: usize = degrees.iter().sum();
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0;
    for &d in &degrees {
        acc += d as f64 / total as f64;
        cdf.push(acc);
    }
    let pick = |rng: &mut ChaCha8Rng| -> usize {
        let r = rng.gen::<f64>();
        cdf.partition_point(|&c| c <= r).min(n - 1)
    };
    let ring = |a: usize, b: usize| -> usize {
        let d = a.abs_diff(b);
        d.min(n - d)
    };
    let m = g.edges();
    let tries = (n as f64 * m as f64 / (n as f64 * (n - 1) as f64 / 2.0)) as usize;
    let rounds = niter * m;
    let mut work = Simple { adj: Vec::new() };
    for _ in 0..rounds {
        let mut attempts = 0usize;
        let mut guard = 0usize;
        while attempts < tries && guard < 100 * tries.max(1) {
            guard += 1;
            let (a, c) = (pick(rng), pick(rng));
            if a == c || adj[a].is_empty() || adj[c].is_empty() {
                continue;
            }
            let b = *adj[a].iter().nth(rng.gen_range(0..adj[a].len())).unwrap();
            let d = *adj[c].iter().nth(rng.gen_range(0..adj[c].len())).unwrap();
            if b == a || b == c || b == d || d == a || d == c {
                continue;
            }
            if !adj[a].contains(&d)
                && !adj[c].contains(&b)
                && (!lattice || ring(a, d) + ring(c, b) <= ring(a, b) + ring(c, d))
            {
                adj[a].remove(&b);
                adj[b].remove(&a);
                adj[c].remove(&d);
                adj[d].remove(&c);
                adj[a].insert(d);
                adj[d].insert(a);
                adj[c].insert(b);
                adj[b].insert(c);
                work.adj = std::mem::take(&mut adj);
                let ok = !connectivity || work.connected(a, b);
                adj = std::mem::take(&mut work.adj);
                if ok {
                    break;
                }
                adj[a].remove(&d);
                adj[d].remove(&a);
                adj[c].remove(&b);
                adj[b].remove(&c);
                adj[a].insert(b);
                adj[b].insert(a);
                adj[c].insert(d);
                adj[d].insert(c);
            }
            attempts += 1;
        }
    }
    Simple { adj }
}

fn rng_from(seed: Option<u64>) -> ChaCha8Rng {
    match seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_entropy(),
    }
}

/// A random (`lattice=false`) or lattice (`lattice=true`) reference graph with the same degree
/// sequence: every node of `graph` (IDs, labels, attributes kept) and the rewired edges.
#[pyfunction]
#[pyo3(signature = (graph, niter, lattice, connectivity=true, seed=None))]
pub fn reference_graph(
    py: Python,
    graph: &Graph,
    niter: usize,
    lattice: bool,
    connectivity: bool,
    seed: Option<Seed>,
) -> PyResult<Graph> {
    let seed = seed.map(u64::from);
    let (ids, g) = simple_from(graph)?;
    let mut rng = rng_from(seed);
    let r = rewire(&g, niter, lattice, connectivity, &mut rng);
    let mut result = Graph::new_rust(false, false);
    let nodes = graph.get_nodes();
    for &id in &ids {
        let node = &nodes[&id];
        let attributes = match &node.attributes {
            Some(d) => Some(d.bind(py).copy()?.unbind()),
            None => None,
        };
        result.add_node_rust(Node {
            id,
            label: node.label.clone(),
            attributes,
            types: node.types,
            time: None,
        })?;
    }
    let mut pairs: Vec<(usize, usize)> = (0..ids.len())
        .flat_map(|u| {
            r.adj[u]
                .iter()
                .filter(move |&&v| u < v)
                .map(move |&v| (u, v))
        })
        .collect();
    pairs.sort_unstable();
    for (a, b) in pairs {
        result.add_edge_rust(Edge {
            id: 0,
            source: ids[a],
            target: ids[b],
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })?;
    }
    Ok(result)
}

/// Small-world coefficients: `sigma` (Humphries and Gurney) or `omega` (Telesford et al.),
/// computed as in NetworkX. Returns `(value, (C, L, C_ref, L_ref))`.
#[pyfunction]
#[pyo3(signature = (graph, kind, niter, nrand, seed=None))]
pub fn small_world(
    graph: &Graph,
    kind: &str,
    niter: usize,
    nrand: usize,
    seed: Option<Seed>,
) -> PyResult<(f64, (f64, f64, f64, f64))> {
    let seed = seed.map(u64::from);
    let (_, g) = simple_from(graph)?;
    if nrand < 1 {
        return value_err("nrand must be at least 1");
    }
    let mut rng = rng_from(seed);
    let l = g.average_path_length()?;
    match kind {
        "sigma" => {
            let c = g.transitivity();
            let (mut cr, mut lr) = (0.0, 0.0);
            for _ in 0..nrand {
                let r = rewire(&g, niter, false, true, &mut rng);
                cr += r.transitivity();
                lr += r.average_path_length()?;
            }
            cr /= nrand as f64;
            lr /= nrand as f64;
            Ok(((c / cr) / (l / lr), (c, l, cr, lr)))
        }
        "omega" => {
            let c = g.average_clustering();
            let mut cl = c;
            let mut lr = 0.0;
            for _ in 0..nrand {
                let r = rewire(&g, 2 * niter, false, true, &mut rng);
                lr += r.average_path_length()?;
                let lat = rewire(&g, niter, true, true, &mut rng);
                cl = cl.max(lat.average_clustering());
            }
            lr /= nrand as f64;
            Ok((lr / l - c / cl, (c, l, cl, lr)))
        }
        _ => value_err(format!("unknown coefficient {kind:?}")),
    }
}

// ---------------------------------------------------------------------------------------------
// Negative cycles
// ---------------------------------------------------------------------------------------------

/// Bellman-Ford arcs (both directions for undirected graphs).
fn bf_arcs(graph: &Graph, idx: &FxHashMap<u64, usize>, weighted: bool) -> Vec<(usize, usize, f64)> {
    let mut arcs = Vec::new();
    for e in edges_by_id(graph) {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        let w = if weighted {
            e.weight.unwrap_or(1.0)
        } else {
            1.0
        };
        arcs.push((a, b, w));
        if !graph.is_directed() && a != b {
            arcs.push((b, a, w));
        }
    }
    arcs
}

/// Bellman-Ford from the given sources (distance 0); returns a node relaxed in round `n`, if
/// any, with the predecessor array.
fn bellman_ford(
    n: usize,
    arcs: &[(usize, usize, f64)],
    sources: &[usize],
) -> (Option<usize>, Vec<usize>) {
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![usize::MAX; n];
    for &s in sources {
        dist[s] = 0.0;
    }
    let mut last = None;
    for _ in 0..n {
        last = None;
        for &(a, b, w) in arcs {
            if dist[a].is_finite() && dist[a] + w < dist[b] {
                dist[b] = dist[a] + w;
                pred[b] = a;
                last = Some(b);
            }
        }
        if last.is_none() {
            break;
        }
    }
    (last, pred)
}

/// Whether any negative cycle exists (reachable from anywhere).
#[pyfunction]
#[pyo3(signature = (graph, weighted=true))]
pub fn negative_edge_cycle(graph: &Graph, weighted: bool) -> bool {
    let (ids, idx) = sorted_ids(graph);
    let arcs = bf_arcs(graph, &idx, weighted);
    let all: Vec<usize> = (0..ids.len()).collect();
    bellman_ford(ids.len(), &arcs, &all).0.is_some()
}

/// A negative cycle reachable from `source`, as node IDs with the first node repeated at the end.
#[pyfunction]
#[pyo3(signature = (graph, source, weighted=true))]
pub fn find_negative_cycle(graph: &Graph, source: u64, weighted: bool) -> PyResult<Vec<u64>> {
    let (ids, idx) = sorted_ids(graph);
    let Some(&s) = idx.get(&source) else {
        return value_err(format!("Source node {source} does not exist"));
    };
    let n = ids.len();
    let arcs = bf_arcs(graph, &idx, weighted);
    let (last, pred) = bellman_ford(n, &arcs, &[s]);
    let Some(mut v) = last else {
        return value_err("no negative cycle is reachable from the source");
    };
    for _ in 0..n {
        v = pred[v];
    }
    let mut cycle = vec![v];
    let mut u = pred[v];
    while u != v {
        cycle.push(u);
        u = pred[u];
    }
    cycle.push(v);
    cycle.reverse();
    Ok(cycle.into_iter().map(|i| ids[i]).collect())
}

/// Goldberg-Radzik single-source shortest paths (negative weights allowed). Returns
/// `(node, predecessor, distance)` for each node reachable from `source`, in node ID order (the
/// source has no predecessor). Each round topologically sorts the nodes reachable through
/// negative reduced-cost arcs from those relabeled in the previous round (finding a negative
/// cycle as a back arc), then scans them in that order, as NetworkX's `goldberg_radzik()` does.
#[pyfunction]
#[pyo3(signature = (graph, source, weighted=true))]
#[allow(clippy::type_complexity)]
pub fn goldberg_radzik(
    graph: &Graph,
    source: u64,
    weighted: bool,
) -> PyResult<Vec<(u64, Option<u64>, f64)>> {
    let (ids, idx) = sorted_ids(graph);
    let Some(&s) = idx.get(&source) else {
        return value_err(format!("Source node {source} does not exist"));
    };
    let n = ids.len();
    let mut succ: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (a, b, w) in bf_arcs(graph, &idx, weighted) {
        if a == b && w < 0.0 {
            return value_err("Negative cycle detected");
        }
        succ[a].push((b, w));
    }

    let mut d = vec![f64::INFINITY; n];
    let mut pred: Vec<Option<usize>> = vec![None; n];
    let mut reached = vec![false; n];
    d[s] = 0.0;
    reached[s] = true;

    // Visit marker doubling as the count of negative reduced-cost arcs on the DFS path
    let mut neg_count: Vec<Option<usize>> = vec![None; n];
    let mut in_stack = vec![false; n];
    let mut relabeled = vec![s];
    let mut is_relabeled = vec![false; n];
    while !relabeled.is_empty() {
        // Topological sort of the nodes reachable through arcs of negative reduced cost
        let mut to_scan: Vec<usize> = Vec::new();
        let mut visited: Vec<usize> = Vec::new();
        for &root in &relabeled {
            if neg_count[root].is_some() || succ[root].iter().all(|&(v, w)| d[root] + w >= d[v]) {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
            in_stack[root] = true;
            neg_count[root] = Some(0);
            visited.push(root);
            while let Some(top) = stack.last_mut() {
                let u = top.0;
                if top.1 == succ[u].len() {
                    to_scan.push(u);
                    stack.pop();
                    in_stack[u] = false;
                    continue;
                }
                let (v, w) = succ[u][top.1];
                top.1 += 1;
                let t = d[u] + w;
                if t < d[v] {
                    d[v] = t;
                    pred[v] = Some(u);
                    reached[v] = true;
                    let count = neg_count[u].unwrap_or(0) + 1;
                    match neg_count[v] {
                        None => {
                            neg_count[v] = Some(count);
                            visited.push(v);
                            stack.push((v, 0));
                            in_stack[v] = true;
                        }
                        Some(c) if in_stack[v] && count > c => {
                            return value_err("Negative cycle detected");
                        }
                        _ => {}
                    }
                }
            }
        }
        for v in visited {
            neg_count[v] = None;
        }
        to_scan.reverse();

        // Relax the out-arcs in topological order
        for &v in &relabeled {
            is_relabeled[v] = false;
        }
        relabeled.clear();
        for &u in &to_scan {
            let d_u = d[u];
            for &(v, w) in &succ[u] {
                if d_u + w < d[v] {
                    d[v] = d_u + w;
                    pred[v] = Some(u);
                    reached[v] = true;
                    if !is_relabeled[v] {
                        is_relabeled[v] = true;
                        relabeled.push(v);
                    }
                }
            }
        }
    }
    Ok((0..n)
        .filter(|&i| reached[i])
        .map(|i| {
            (
                ids[i],
                if i == s {
                    None
                } else {
                    pred[i].map(|p| ids[p])
                },
                d[i],
            )
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------
// Link prediction
// ---------------------------------------------------------------------------------------------

/// Link prediction scores for node pairs (all non-adjacent pairs if `pairs` is None), on the
/// underlying simple undirected graph: `"ccpa"` (common neighbor and centrality based
/// parameterized algorithm), `"cn_sh"` and `"ra_sh"` (Soundarajan-Hopcroft) and
/// `"within_inter_cluster"`. Community-aware scores take a community value per node.
#[pyfunction]
#[pyo3(signature = (graph, kind, pairs=None, community=None, alpha=0.8, delta=0.001))]
pub fn link_scores(
    graph: &Graph,
    kind: &str,
    pairs: Option<Vec<(u64, u64)>>,
    community: Option<FxHashMap<u64, i64>>,
    alpha: f64,
    delta: f64,
) -> PyResult<Vec<(u64, u64, f64)>> {
    if graph.is_directed() {
        return value_err("link prediction scores require an undirected graph");
    }
    let (ids, idx) = sorted_ids(graph);
    let n = ids.len();
    let mut adj: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
    for e in graph.get_edges_internal() {
        let (a, b) = (idx[&e.source], idx[&e.target]);
        adj[a].insert(b);
        adj[b].insert(a);
    }
    let degree = |v: usize| adj[v].len() + adj[v].contains(&v) as usize;
    let pair_list: Vec<(usize, usize)> = match pairs {
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for (u, v) in list {
                match (idx.get(&u), idx.get(&v)) {
                    (Some(&a), Some(&b)) => out.push((a, b)),
                    _ => {
                        return value_err(format!("pair ({u}, {v}) has a node that does not exist"))
                    }
                }
            }
            out
        }
        None => (0..n)
            .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
            .filter(|&(u, v)| !adj[u].contains(&v))
            .collect(),
    };
    let comm: Option<Vec<i64>> = match (&community, kind) {
        (_, "ccpa") => None,
        (Some(map), _) => {
            let mut c = Vec::with_capacity(n);
            for &id in &ids {
                match map.get(&id) {
                    Some(&x) => c.push(x),
                    None => return value_err(format!("node {id} has no community value")),
                }
            }
            Some(c)
        }
        (None, _) => return value_err("this score needs community information"),
    };
    let common = |u: usize, v: usize| -> Vec<usize> {
        adj[u]
            .iter()
            .copied()
            .filter(|&w| w != u && w != v && adj[v].contains(&w))
            .collect()
    };
    // BFS distances on demand for CCPA
    let mut dist_cache: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut out = Vec::with_capacity(pair_list.len());
    for (u, v) in pair_list {
        if u == v {
            return value_err("self-pairs are not supported");
        }
        let cn = common(u, v);
        let score = match kind {
            "ccpa" => {
                if alpha == 1.0 {
                    cn.len() as f64
                } else {
                    let dist = dist_cache.entry(u).or_insert_with(|| {
                        let mut d = vec![usize::MAX; n];
                        d[u] = 0;
                        let mut q = VecDeque::from([u]);
                        while let Some(x) = q.pop_front() {
                            for &y in &adj[x] {
                                if d[y] == usize::MAX {
                                    d[y] = d[x] + 1;
                                    q.push_back(y);
                                }
                            }
                        }
                        d
                    });
                    let path = if dist[v] == usize::MAX {
                        f64::INFINITY
                    } else {
                        dist[v] as f64
                    };
                    alpha * cn.len() as f64 + (1.0 - alpha) * n as f64 / path
                }
            }
            "cn_sh" => {
                let c = comm.as_ref().unwrap();
                let bonus = if c[u] == c[v] {
                    cn.iter().filter(|&&w| c[w] == c[u]).count()
                } else {
                    0
                };
                (cn.len() + bonus) as f64
            }
            "ra_sh" => {
                let c = comm.as_ref().unwrap();
                if c[u] != c[v] {
                    0.0
                } else {
                    cn.iter()
                        .filter(|&&w| c[w] == c[u])
                        .map(|&w| 1.0 / degree(w) as f64)
                        .sum()
                }
            }
            "within_inter_cluster" => {
                if delta <= 0.0 {
                    return value_err("delta must be greater than zero");
                }
                let c = comm.as_ref().unwrap();
                if c[u] != c[v] {
                    0.0
                } else {
                    let within = cn.iter().filter(|&&w| c[w] == c[u]).count();
                    within as f64 / ((cn.len() - within) as f64 + delta)
                }
            }
            _ => return value_err(format!("unknown score {kind:?}")),
        };
        out.push((ids[u], ids[v], score));
    }
    Ok(out)
}

#[cfg(test)]
mod cut_tree_tests {
    use super::*;

    /// Gusfield's Gomory-Hu tree, joined at tree edges of value `k` or more
    fn gusfield_classes(n: usize, edges: &[(usize, usize, i64)], k: i64) -> Vec<Vec<usize>> {
        let mut parent = vec![0usize; n];
        let mut fl = vec![0i64; n];
        for s in 1..n {
            let t = parent[s];
            let mut net = Dinic::new(n);
            for &(a, b, c) in edges {
                net.add(a, b, c, c);
            }
            let value = net.max_flow(s, t);
            let side = net.source_side(s);
            fl[s] = value;
            for i in 0..n {
                if i != s && side[i] && parent[i] == t {
                    parent[i] = s;
                }
            }
            if t != 0 && side[parent[t]] {
                parent[s] = parent[t];
                parent[t] = s;
                fl[s] = fl[t];
                fl[t] = value;
            }
        }
        let mut root: Vec<usize> = (0..n).collect();
        for s in 1..n {
            if fl[s] >= k {
                let (a, b) = (find_root(&mut root, s), find_root(&mut root, parent[s]));
                root[a] = b;
            }
        }
        partition((0..n).map(|v| find_root(&mut root, v)).collect())
    }

    fn partition(class: Vec<usize>) -> Vec<Vec<usize>> {
        let mut groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (v, c) in class.into_iter().enumerate() {
            groups.entry(c).or_default().push(v);
        }
        let mut out: Vec<Vec<usize>> = groups.into_values().collect();
        out.sort();
        out
    }

    #[test]
    fn cut_tree_matches_gusfield() {
        let mut state = 11u64;
        let mut rand = |k: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % k as u64) as usize
        };
        for case in 0..20_000 {
            let n = 1 + rand(24);
            // Clusters of random density, joined by a few edges
            let mut unit = Vec::new();
            let mut start = 0;
            while start < n {
                let size = (1 + rand(8)).min(n - start);
                let density = 1 + rand(10);
                for a in start..start + size {
                    for b in a + 1..start + size {
                        if rand(10) < density {
                            unit.push((a, b));
                        }
                    }
                }
                if start > 0 {
                    for _ in 0..rand(5) {
                        unit.push((rand(start), start + rand(size)));
                    }
                }
                start += size;
            }
            for _ in 0..rand(n + 1) {
                let e = (rand(n), rand(n));
                unit.push(e);
                if rand(3) == 0 {
                    unit.push(e);
                }
            }
            let k = 2 + rand(5) as i64;
            let merged = merge_parallel(unit.iter().map(|&(a, b)| (a, b, 1)).collect());
            let expected = gusfield_classes(n, &merged, k);
            assert_eq!(components_at(n, &unit, k), expected, "case {case}");
            let direct = CutTree::new(n, &merged, k).classes(n);
            assert_eq!(partition(direct), expected, "case {case} (no merge rounds)");
            // Weighted edges, as the merge rounds leave them
            let weighted: Vec<(usize, usize, i64)> = merged
                .iter()
                .map(|&(a, b, _)| (a, b, 1 + rand(4) as i64))
                .collect();
            let expected = gusfield_classes(n, &weighted, k);
            let direct = CutTree::new(n, &weighted, k).classes(n);
            assert_eq!(partition(direct), expected, "case {case} (weighted)");
        }
    }

    /// The smallest max flow from node 0 to another node
    fn smallest_flow(n: usize, edges: &[(usize, usize, i64)]) -> i64 {
        (1..n)
            .map(|v| {
                let mut net = Dinic::new(n);
                for &(a, b, c) in edges {
                    net.add(a, b, c, c);
                }
                net.max_flow(0, v)
            })
            .min()
            .unwrap_or(i64::MAX)
    }

    #[test]
    fn multigraph_edge_connectivity_matches_flows() {
        let mut state = 29u64;
        let mut rand = |k: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % k as u64) as usize
        };
        for case in 0..20_000 {
            let n = 2 + rand(24);
            // A random tree, so the graph is connected, then clusters and doubled edges
            let mut unit: Vec<(usize, usize)> = (1..n).map(|v| (rand(v), v)).collect();
            let mut start = 0;
            while start < n {
                let size = (1 + rand(8)).min(n - start);
                let density = 1 + rand(10);
                for a in start..start + size {
                    for b in a + 1..start + size {
                        for _ in 0..1 + rand(3) {
                            if rand(10) < density {
                                unit.push((a, b));
                            }
                        }
                    }
                }
                start += size;
            }
            for _ in 0..rand(2 * n + 1) {
                let e = (rand(n), rand(n));
                if e.0 != e.1 {
                    unit.extend([e; 2]);
                }
            }
            let merged = merge_parallel(unit.iter().map(|&(a, b)| (a, b, 1)).collect());
            let expected = smallest_flow(n, &merged);
            let limit = if rand(4) == 0 {
                1 + rand(8) as i64
            } else {
                i64::MAX
            };
            let got = multigraph_edge_connectivity(n, &unit, limit);
            assert_eq!(got, expected.min(limit), "case {case}");
            // Weighted edges, without the merge rounds
            let weighted: Vec<(usize, usize, i64)> = merged
                .iter()
                .map(|&(a, b, _)| (a, b, 1 + rand(4) as i64))
                .collect();
            let k = 1 + rand(12) as i64;
            let got = CutTree::new(n, &weighted, k).smallest_cut();
            assert_eq!(
                got,
                smallest_flow(n, &weighted).min(k),
                "case {case} (weighted)"
            );
        }
    }
}
