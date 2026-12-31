//! Temporal motifs and cycles. A δ-temporal motif is a sequence of edges in order of time, each
//! strictly after the one before, with the last at most δ after the first (Paranjape, Benson and
//! Leskovec, 2017). Edges at the same time aren't in order, so a motif never has two of them. An
//! edge's time is its start (for a span, too), and untimed edges are left out.
//!
//! The counts of the 36 motifs of three edges on two or three nodes follow the paper's fast
//! algorithms, as SNAP's `TempMotifCounter` implements them: a pass over the edges of each pair
//! of nodes (two-node motifs), over each node's edges (stars, less the two-node motifs they
//! include) and over the edges of the static triangles, each assigned to its pair with the most
//! edges (triangles). Each pass slides a window of δ over the edges in order of time, and takes
//! the edges at a time together, so that it never counts two of them in order. The counts are in
//! SNAP's layouts, which `counts_grid()` puts in the paper's 6 × 6 grid: row `i` is the second
//! edge and column `j` the third, after a first edge `a → b`.
//!
//! The instances of a pattern, and the cycles, are found by searches from each edge: a pattern
//! maps its nodes to distinct nodes, edge by edge, and a cycle's search is pruned by the latest
//! departure from each node that still gets back to the first edge's source in time (a cycle of
//! Kumar and Calders, 2018: simple, with each edge after the one before).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{key_float, key_value, TimeKind};
use crate::graph::Graph;

/// No node
const NONE: u32 = u32::MAX;

/// The instances of a pattern: the nodes the pattern's nodes map to (one after another for each
/// instance), the IDs of its edges in order, and the times of its first and last edges
pub(crate) type MotifRows = (Vec<u64>, Vec<u64>, Vec<PyObject>, Vec<PyObject>);

/// The cycles: their lengths, their nodes from the first edge's source and their edges in order
/// (one cycle after another), and the times of their first and last edges
pub(crate) type CycleRows = (Vec<u32>, Vec<u64>, Vec<u64>, Vec<PyObject>, Vec<PyObject>);

// --- Time windows ------------------------------------------------------------------------------

/// The most time from the first edge of a motif or cycle to the last, in keys
#[derive(Clone, Copy, Debug)]
enum Delta {
    Int(i128),
    /// A float, for float times
    Float(f64),
    Any,
}

impl Delta {
    fn new(kind: TimeKind, value: Option<&Bound<'_, PyAny>>) -> PyResult<Delta> {
        Ok(match value {
            None => Delta::Any,
            Some(value) if kind == TimeKind::Float => Delta::Float(value.extract()?),
            Some(value) => Delta::Int(value.extract::<i64>()? as i128),
        })
    }

    /// Whether `last` is at most δ after `first`
    fn within(self, first: i64, last: i64) -> bool {
        if first == last {
            return true;
        }
        match self {
            Delta::Int(d) => last as i128 - first as i128 <= d,
            Delta::Float(d) => key_float(last) - key_float(first) <= d,
            Delta::Any => true,
        }
    }
}

/// The end of the run of items from `i` at the same time
fn run_end<T>(items: &[T], i: usize, time: impl Fn(&T) -> i64) -> usize {
    let t = time(&items[i]);
    let mut end = i + 1;
    while end < items.len() && time(&items[end]) == t {
        end += 1;
    }
    end
}

// --- The timed edges ---------------------------------------------------------------------------

/// A timed edge, from `s` to `d` (nodes numbered in ID order), at its start `t`
#[derive(Clone, Copy, Debug)]
struct Event {
    t: i64,
    eid: u64,
    s: u32,
    d: u32,
}

/// The timed edges other than loops, in order of time and then of ID, with the edge lists of
/// each node and pair (positions in `list`, in order of time)
struct Events {
    ids: Vec<u64>,
    list: Vec<Event>,
    /// By source, and by target; on an undirected graph, both are by either end
    out: Vec<Vec<u32>>,
    into: Vec<Vec<u32>>,
    /// By `(source, target)`, or on an undirected graph, by the ends in order
    pairs: FxHashMap<(u32, u32), Vec<u32>>,
    directed: bool,
}

impl Events {
    fn new(graph: &Graph) -> Events {
        let mut ids: Vec<u64> = graph.nodes.keys().copied().collect();
        ids.sort_unstable();
        let index: FxHashMap<u64, u32> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i as u32))
            .collect();
        let mut list: Vec<Event> = graph
            .edges
            .iter()
            .filter(|e| e.source != e.target)
            .filter_map(|e| {
                let t = e.time.as_ref()?.start?;
                Some(Event {
                    t,
                    eid: e.id,
                    s: index[&e.source],
                    d: index[&e.target],
                })
            })
            .collect();
        list.sort_unstable_by_key(|e| (e.t, e.eid));
        let n = ids.len();
        let (mut out, mut into) = (vec![Vec::new(); n], vec![Vec::new(); n]);
        let mut pairs: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
        for (i, e) in list.iter().enumerate() {
            let i = i as u32;
            out[e.s as usize].push(i);
            into[e.d as usize].push(i);
            if !graph.directed {
                out[e.d as usize].push(i);
                into[e.s as usize].push(i);
            }
            let key = match graph.directed {
                true => (e.s, e.d),
                false => (e.s.min(e.d), e.s.max(e.d)),
            };
            pairs.entry(key).or_default().push(i);
        }
        Events {
            ids,
            list,
            out,
            into,
            pairs,
            directed: graph.directed,
        }
    }

    fn time(&self, i: u32) -> i64 {
        self.list[i as usize].t
    }

    /// The edges of `edges` after `after` (all of them, for `None`)
    fn after<'a>(&self, edges: &'a [u32], after: Option<i64>) -> &'a [u32] {
        match after {
            None => edges,
            Some(t) => &edges[edges.partition_point(|&i| self.time(i) <= t)..],
        }
    }
}

// --- Counting the motifs of three edges --------------------------------------------------------

/// The counts of the sequences of three edges in order of time and within δ, by the edges' keys
/// (`0..k`): `counts[(a * k + b) * k + c]` for keys `a`, `b` and `c`. `edges` are `(time, key)`
/// in order of time.
fn sequences(edges: &[(i64, usize)], k: usize, delta: Delta) -> Vec<i64> {
    let (mut one, mut two, mut three) = (vec![0; k], vec![0; k * k], vec![0; k * k * k]);
    let time = |e: &(i64, usize)| e.0;
    let (mut start, mut i) = (0, 0);
    while i < edges.len() {
        let end = run_end(edges, i, time);
        let t = edges[i].0;
        // The earliest edges leave the window a time at a time: a pair starting with one of
        // them ends with an edge still in the window, after it
        while start < i && !delta.within(edges[start].0, t) {
            let stop = run_end(edges, start, time);
            for &(_, a) in &edges[start..stop] {
                one[a] -= 1;
            }
            for &(_, a) in &edges[start..stop] {
                for b in 0..k {
                    two[a * k + b] -= one[b];
                }
            }
            start = stop;
        }
        // The edges at `t` end sequences of the edges before them only
        for &(_, c) in &edges[i..end] {
            for ab in 0..k * k {
                three[ab * k + c] += two[ab];
            }
        }
        for &(_, b) in &edges[i..end] {
            for a in 0..k {
                two[a * k + b] += one[a];
            }
        }
        for &(_, a) in &edges[i..end] {
            one[a] += 1;
        }
        i = end;
    }
    three
}

/// `(a, b, c)` as an index of a 2 × 2 × 2 counter
fn at(a: usize, b: usize, c: usize) -> usize {
    a * 4 + b * 2 + c
}

/// The two-node motifs, by pair: `(first, second, third)` keys, 0 for an edge from the pair's
/// first node to its second and 1 for one back
fn pair_sequences(events: &Events, pair: &[u32], first: u32, delta: Delta) -> Vec<i64> {
    let edges: Vec<(i64, usize)> = pair
        .iter()
        .map(|&i| {
            let e = &events.list[i as usize];
            (e.t, (e.s != first) as usize)
        })
        .collect();
    sequences(&edges, 2, delta)
}

/// The three-edge star motifs around a node: the first two edges with one neighbor and the
/// third with another (`pre`), the last two with one (`pos`) or the first and last with one
/// (`mid`), by the edges' directions, 0 out of the center and 1 into it
#[derive(Default)]
struct Stars {
    pre: [i64; 8],
    pos: [i64; 8],
    mid: [i64; 8],
}

/// Add the star motifs around a node whose edges are `(time, neighbor, direction)`, in order of
/// time, with `nbrs` neighbors. They include the two-node motifs of each neighbor, which the
/// caller takes off.
fn add_stars(edges: &[(i64, usize, usize)], nbrs: usize, delta: Delta, stars: &mut Stars) {
    // The edges in the windows before and after the current ones, by neighbor and direction,
    // and the pairs of edges with the same neighbor in them (`mid`: one before, one after)
    let (mut pre_nodes, mut pos_nodes) = (vec![[0i64; 2]; nbrs], vec![[0i64; 2]; nbrs]);
    let (mut pre_sum, mut pos_sum, mut mid_sum) = ([[0i64; 2]; 2], [[0i64; 2]; 2], [[0i64; 2]; 2]);
    let time = |e: &(i64, usize, usize)| e.0;
    let (mut start, mut end, mut j) = (0, 0, 0);
    while j < edges.len() {
        let stop = run_end(edges, j, time);
        let t = edges[j].0;
        while start < j && !delta.within(edges[start].0, t) {
            let run = start..run_end(edges, start, time);
            for &(_, nbr, dir) in &edges[run.clone()] {
                pre_nodes[nbr][dir] -= 1;
            }
            for &(_, nbr, dir) in &edges[run.clone()] {
                for i in 0..2 {
                    pre_sum[dir][i] -= pre_nodes[nbr][i];
                }
            }
            start = run.end;
        }
        while end < edges.len() && delta.within(t, edges[end].0) {
            let run = end..run_end(edges, end, time);
            for &(_, nbr, dir) in &edges[run.clone()] {
                for i in 0..2 {
                    pos_sum[i][dir] += pos_nodes[nbr][i];
                }
            }
            for &(_, nbr, dir) in &edges[run.clone()] {
                pos_nodes[nbr][dir] += 1;
            }
            end = run.end;
        }
        let now = &edges[j..stop];
        // The edges at `t` leave the window after
        for &(_, nbr, dir) in now {
            pos_nodes[nbr][dir] -= 1;
        }
        for &(_, nbr, dir) in now {
            for i in 0..2 {
                pos_sum[dir][i] -= pos_nodes[nbr][i];
            }
        }
        // are the middle of the pairs around them,
        for &(_, nbr, dir) in now {
            for i in 0..2 {
                mid_sum[i][dir] -= pre_nodes[nbr][i];
            }
        }
        for &(_, _, dir) in now {
            for a in 0..2 {
                for b in 0..2 {
                    stars.pre[at(a, b, dir)] += pre_sum[a][b];
                    stars.pos[at(dir, a, b)] += pos_sum[a][b];
                    stars.mid[at(a, dir, b)] += mid_sum[a][b];
                }
            }
        }
        // start pairs with the edges after them
        for &(_, nbr, dir) in now {
            for i in 0..2 {
                mid_sum[dir][i] += pos_nodes[nbr][i];
            }
        }
        // and join the window before
        for &(_, nbr, dir) in now {
            for i in 0..2 {
                pre_sum[i][dir] += pre_nodes[nbr][i];
            }
        }
        for &(_, nbr, dir) in now {
            pre_nodes[nbr][dir] += 1;
        }
        j = stop;
    }
}

/// An edge of a triangle seen from its pair `(u, v)`: `nbr` 0 for `u → v`, 1 for `v → u`, and
/// from 2 for the edges to and from a third node, `dir` 0 into `u` or `v` and 1 out of it,
/// `side` 0 for `u` and 1 for `v`
#[derive(Clone, Copy)]
struct Side {
    t: i64,
    nbr: usize,
    dir: usize,
    side: usize,
}

/// Add the triangle motifs on the pair `(u, v)` and the third nodes assigned to it, whose edges
/// are `edges`, in order of time, with `nbrs` third nodes (numbered from 2). `counts` are in
/// SNAP's layout (see `counts_grid()`).
fn add_triangles(edges: &[Side], nbrs: usize, delta: Delta, counts: &mut [i64; 8]) {
    // Each third node's edges in the windows before and after, by direction and side, and the
    // pairs of its edges on opposite sides (`[side of the first][its dir][dir of the second]`)
    let (mut pre_nodes, mut pos_nodes) = (
        vec![[[0i64; 2]; 2]; nbrs + 2],
        vec![[[0i64; 2]; 2]; nbrs + 2],
    );
    let mut pre_sum = [[[0i64; 2]; 2]; 2];
    let mut pos_sum = [[[0i64; 2]; 2]; 2];
    let mut mid_sum = [[[0i64; 2]; 2]; 2];
    let third = |e: &&Side| e.nbr >= 2;
    let time = |e: &Side| e.t;
    let (mut start, mut end, mut j) = (0, 0, 0);
    while j < edges.len() {
        let stop = run_end(edges, j, time);
        let t = edges[j].t;
        while start < j && !delta.within(edges[start].t, t) {
            let run = start..run_end(edges, start, time);
            for e in edges[run.clone()].iter().filter(third) {
                pre_nodes[e.nbr][e.dir][e.side] -= 1;
            }
            for e in edges[run.clone()].iter().filter(third) {
                for i in 0..2 {
                    pre_sum[e.side][e.dir][i] -= pre_nodes[e.nbr][i][1 - e.side];
                }
            }
            start = run.end;
        }
        while end < edges.len() && delta.within(t, edges[end].t) {
            let run = end..run_end(edges, end, time);
            for e in edges[run.clone()].iter().filter(third) {
                for i in 0..2 {
                    pos_sum[1 - e.side][i][e.dir] += pos_nodes[e.nbr][i][1 - e.side];
                }
            }
            for e in edges[run.clone()].iter().filter(third) {
                pos_nodes[e.nbr][e.dir][e.side] += 1;
            }
            end = run.end;
        }
        let now = &edges[j..stop];
        for e in now.iter().filter(third) {
            pos_nodes[e.nbr][e.dir][e.side] -= 1;
        }
        for e in now.iter().filter(third) {
            for i in 0..2 {
                pos_sum[e.side][e.dir][i] -= pos_nodes[e.nbr][i][1 - e.side];
            }
        }
        for e in now.iter().filter(third) {
            for i in 0..2 {
                mid_sum[1 - e.side][i][e.dir] -= pre_nodes[e.nbr][i][1 - e.side];
            }
        }
        for e in now.iter().filter(|e| e.nbr < 2) {
            let (x, y) = if e.nbr == 0 { (1, 0) } else { (0, 1) };
            counts[at(0, 0, 0)] += mid_sum[x][0][0] + pos_sum[x][0][1] + pre_sum[y][1][1];
            counts[at(1, 0, 0)] += mid_sum[x][1][0] + pos_sum[y][0][1] + pre_sum[y][0][1];
            counts[at(0, 1, 0)] += mid_sum[y][0][0] + pos_sum[x][1][1] + pre_sum[y][1][0];
            counts[at(1, 1, 0)] += mid_sum[y][1][0] + pos_sum[y][1][1] + pre_sum[y][0][0];
            counts[at(0, 0, 1)] += mid_sum[x][0][1] + pos_sum[x][0][0] + pre_sum[x][1][1];
            counts[at(1, 0, 1)] += mid_sum[x][1][1] + pos_sum[y][0][0] + pre_sum[x][0][1];
            counts[at(0, 1, 1)] += mid_sum[y][0][1] + pos_sum[x][1][0] + pre_sum[x][1][0];
            counts[at(1, 1, 1)] += mid_sum[y][1][1] + pos_sum[y][1][0] + pre_sum[x][0][0];
        }
        for e in now.iter().filter(third) {
            for i in 0..2 {
                mid_sum[e.side][e.dir][i] += pos_nodes[e.nbr][i][1 - e.side];
            }
        }
        for e in now.iter().filter(third) {
            for i in 0..2 {
                pre_sum[1 - e.side][i][e.dir] += pre_nodes[e.nbr][i][1 - e.side];
            }
        }
        for e in now.iter().filter(third) {
            pre_nodes[e.nbr][e.dir][e.side] += 1;
        }
        j = stop;
    }
}

/// The counts in the paper's grid, from SNAP's layouts: `two[a][b]` the two-node motifs (as
/// `Count3TEdge2Node()` gives them), `stars` the star motifs and `triangles` the triangles
fn counts_grid(two: [[i64; 2]; 2], stars: &Stars, triangles: &[i64; 8]) -> [[i64; 6]; 6] {
    let mut g = [[0; 6]; 6];
    g[4][0] = two[0][0];
    g[4][1] = two[0][1];
    g[5][0] = two[1][0];
    g[5][1] = two[1][1];
    let (pre, pos, mid) = (&stars.pre, &stars.pos, &stars.mid);
    g[0][0] = mid[at(1, 1, 1)];
    g[0][1] = mid[at(1, 1, 0)];
    g[0][4] = pos[at(1, 1, 0)];
    g[0][5] = pos[at(1, 1, 1)];
    g[1][0] = mid[at(1, 0, 1)];
    g[1][1] = mid[at(1, 0, 0)];
    g[1][4] = pos[at(1, 0, 0)];
    g[1][5] = pos[at(1, 0, 1)];
    g[2][0] = mid[at(0, 1, 0)];
    g[2][1] = mid[at(0, 1, 1)];
    g[2][2] = pos[at(0, 1, 0)];
    g[2][3] = pos[at(0, 1, 1)];
    g[3][0] = mid[at(0, 0, 0)];
    g[3][1] = mid[at(0, 0, 1)];
    g[3][2] = pos[at(0, 0, 0)];
    g[3][3] = pos[at(0, 0, 1)];
    g[4][2] = pre[at(0, 1, 0)];
    g[4][3] = pre[at(0, 1, 1)];
    g[4][4] = pre[at(1, 0, 0)];
    g[4][5] = pre[at(1, 0, 1)];
    g[5][2] = pre[at(0, 0, 0)];
    g[5][3] = pre[at(0, 0, 1)];
    g[5][4] = pre[at(1, 1, 0)];
    g[5][5] = pre[at(1, 1, 1)];
    g[0][2] = triangles[at(0, 0, 0)];
    g[0][3] = triangles[at(0, 0, 1)];
    g[1][2] = triangles[at(0, 1, 0)];
    g[1][3] = triangles[at(0, 1, 1)];
    g[2][4] = triangles[at(1, 0, 0)];
    g[2][5] = triangles[at(1, 0, 1)];
    g[3][4] = triangles[at(1, 1, 0)];
    g[3][5] = triangles[at(1, 1, 1)];
    g
}

/// The counts of the 36 motifs of three edges on two or three nodes, in the paper's grid
fn motif_counts(events: &Events, delta: Delta) -> [[i64; 6]; 6] {
    let n = events.ids.len();
    let mut pairs: Vec<(&(u32, u32), &Vec<u32>)> = events.pairs.iter().collect();
    pairs.sort_unstable_by_key(|(key, _)| **key);
    // Two-node motifs, on the pairs with the ends in order
    let mut by_pair: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for (&(s, d), list) in &pairs {
        by_pair
            .entry((s.min(d), s.max(d)))
            .or_default()
            .extend(list.iter());
    }
    let mut unordered: Vec<((u32, u32), Vec<u32>)> = by_pair.into_iter().collect();
    unordered.sort_unstable_by_key(|(key, _)| *key);
    let mut two = [[0i64; 2]; 2];
    // The two-node motifs the stars count, around both ends
    let mut within_stars = [0i64; 8];
    for (key, list) in unordered.iter_mut() {
        list.sort_unstable();
        let local = pair_sequences(events, list, key.0, delta);
        let l = |a, b, c| local[at(a, b, c)];
        two[0][0] += l(0, 1, 0) + l(1, 0, 1);
        two[0][1] += l(1, 0, 0) + l(0, 1, 1);
        two[1][0] += l(0, 0, 0) + l(1, 1, 1);
        two[1][1] += l(0, 0, 1) + l(1, 1, 0);
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    within_stars[at(a, b, c)] += l(a, b, c) + l(1 - a, 1 - b, 1 - c);
                }
            }
        }
    }
    // Stars, around each node
    let mut stars = Stars::default();
    let mut slot = vec![NONE; n];
    for center in 0..n as u32 {
        let mut touching: Vec<u32> = events.out[center as usize].clone();
        if events.directed {
            touching.extend(&events.into[center as usize]);
        }
        touching.sort_unstable();
        touching.dedup();
        let mut nbrs = Vec::new();
        let edges: Vec<(i64, usize, usize)> = touching
            .iter()
            .map(|&i| {
                let e = &events.list[i as usize];
                let (nbr, dir) = if e.s == center { (e.d, 0) } else { (e.s, 1) };
                if slot[nbr as usize] == NONE {
                    slot[nbr as usize] = nbrs.len() as u32;
                    nbrs.push(nbr);
                }
                (e.t, slot[nbr as usize] as usize, dir)
            })
            .collect();
        add_stars(&edges, nbrs.len(), delta, &mut stars);
        for nbr in nbrs {
            slot[nbr as usize] = NONE;
        }
    }
    for i in 0..8 {
        stars.pre[i] -= within_stars[i];
        stars.pos[i] -= within_stars[i];
        stars.mid[i] -= within_stars[i];
    }
    // Triangles, each on its pair with the most edges
    let mut adjacent: Vec<Vec<u32>> = vec![Vec::new(); n];
    for ((u, v), _) in &unordered {
        adjacent[*u as usize].push(*v);
        adjacent[*v as usize].push(*u);
    }
    let size: FxHashMap<(u32, u32), usize> = unordered
        .iter()
        .map(|(key, list)| (*key, list.len()))
        .collect();
    let pair_of = |a: u32, b: u32| (a.min(b), a.max(b));
    let mut rank: Vec<u32> = (0..n as u32).collect();
    rank.sort_unstable_by_key(|&u| (adjacent[u as usize].len(), u));
    let mut order = vec![0usize; n];
    for (i, &u) in rank.iter().enumerate() {
        order[u as usize] = i;
    }
    let mut assigned: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for u in 0..n as u32 {
        let higher: Vec<u32> = adjacent[u as usize]
            .iter()
            .copied()
            .filter(|&v| order[v as usize] > order[u as usize])
            .collect();
        for (i, &v) in higher.iter().enumerate() {
            for &w in &higher[i + 1..] {
                if !size.contains_key(&pair_of(v, w)) {
                    continue;
                }
                let (uv, uw, vw) = (
                    size[&pair_of(u, v)],
                    size[&pair_of(u, w)],
                    size[&pair_of(v, w)],
                );
                let (pair, third) = if uv >= uw.max(vw) {
                    (pair_of(u, v), w)
                } else if uw >= vw {
                    (pair_of(u, w), v)
                } else {
                    (pair_of(v, w), u)
                };
                assigned.entry(pair).or_default().push(third);
            }
        }
    }
    let mut assigned: Vec<((u32, u32), Vec<u32>)> = assigned.into_iter().collect();
    assigned.sort_unstable_by_key(|(key, _)| *key);
    let lists: FxHashMap<(u32, u32), &Vec<u32>> =
        unordered.iter().map(|(key, list)| (*key, list)).collect();
    let mut triangles = [0i64; 8];
    for ((u, v), thirds) in &assigned {
        let mut edges: Vec<(u32, Side)> = Vec::new();
        let side = |i: u32, nbr: usize, dir: usize, side: usize| {
            let t = events.list[i as usize].t;
            (i, Side { t, nbr, dir, side })
        };
        for &i in lists[&(*u, *v)].iter() {
            let from_u = events.list[i as usize].s == *u;
            edges.push(if from_u {
                side(i, 0, 0, 1)
            } else {
                side(i, 1, 0, 0)
            });
        }
        for (k, &w) in thirds.iter().enumerate() {
            for (end, which) in [(*u, 0), (*v, 1)] {
                for &i in lists[&pair_of(w, end)].iter() {
                    let into = events.list[i as usize].s == w;
                    edges.push(side(i, k + 2, (!into) as usize, which));
                }
            }
        }
        edges.sort_unstable_by_key(|(i, _)| *i);
        let edges: Vec<Side> = edges.into_iter().map(|(_, s)| s).collect();
        add_triangles(&edges, thirds.len(), delta, &mut triangles);
    }
    counts_grid(two, &stars, &triangles)
}

// --- Instances of a pattern --------------------------------------------------------------------

/// A search for the instances of a pattern, edge by edge
struct Search<'a> {
    events: &'a Events,
    delta: Delta,
    /// The pattern's edges, between its nodes `0..k`
    pattern: &'a [(u32, u32)],
    /// The node each pattern node maps to, and which nodes are mapped to
    map: Vec<u32>,
    used: Vec<bool>,
    chosen: Vec<u32>,
    limit: Option<usize>,
    found: Vec<(Vec<u32>, Vec<u32>)>,
    /// The edge sequences found, on an undirected graph, where a pair of nodes can map either
    /// way round onto the same edges
    seen: FxHashSet<Vec<u32>>,
}

impl Search<'_> {
    fn full(&self) -> bool {
        self.limit.is_some_and(|limit| self.found.len() >= limit)
    }

    fn take(&mut self, x: u32, a: u32) -> bool {
        let fresh = self.map[x as usize] == NONE;
        if fresh {
            self.map[x as usize] = a;
            self.used[a as usize] = true;
        }
        fresh
    }

    fn free(&mut self, x: u32, fresh: bool) {
        if fresh {
            let a = self.map[x as usize];
            self.used[a as usize] = false;
            self.map[x as usize] = NONE;
        }
    }

    /// Whether pattern node `x` can map to node `a`
    fn fits(&self, x: u32, a: u32) -> bool {
        match self.map[x as usize] {
            NONE => !self.used[a as usize],
            mapped => mapped == a,
        }
    }

    /// Extend the instance with its `i`-th edge, and stop once the limit is reached
    fn step(&mut self, i: usize) {
        if i == self.pattern.len() {
            if !self.events.directed && !self.seen.insert(self.chosen.clone()) {
                return;
            }
            self.found.push((self.map.clone(), self.chosen.clone()));
            return;
        }
        let events = self.events;
        let (x, y) = self.pattern[i];
        let (mx, my) = (self.map[x as usize], self.map[y as usize]);
        let all: Vec<u32>;
        let candidates: &[u32] = match (mx, my) {
            (NONE, NONE) => {
                all = (0..events.list.len() as u32).collect();
                &all
            }
            (a, NONE) => &events.out[a as usize],
            (NONE, b) => &events.into[b as usize],
            (a, b) => {
                let key = if events.directed {
                    (a, b)
                } else {
                    (a.min(b), a.max(b))
                };
                events.pairs.get(&key).map_or(&[], |list| list.as_slice())
            }
        };
        let first = self.chosen.first().map(|&e| events.time(e));
        let last = self.chosen.last().map(|&e| events.time(e));
        for &e in events.after(candidates, last) {
            let edge = events.list[e as usize];
            if first.is_some_and(|first| !self.delta.within(first, edge.t)) {
                break;
            }
            let ways = [(edge.s, edge.d), (edge.d, edge.s)];
            for &(a, b) in &ways[..if events.directed { 1 } else { 2 }] {
                if !self.fits(x, a) {
                    continue;
                }
                let fresh_x = self.take(x, a);
                if self.fits(y, b) {
                    let fresh_y = self.take(y, b);
                    self.chosen.push(e);
                    self.step(i + 1);
                    self.chosen.pop();
                    self.free(y, fresh_y);
                }
                self.free(x, fresh_x);
                if self.full() {
                    return;
                }
            }
        }
    }
}

// --- Cycles ------------------------------------------------------------------------------------

/// A search for the cycles that start with an edge
struct Cycles<'a> {
    events: &'a Events,
    delta: Delta,
    max_length: Option<usize>,
    limit: Option<usize>,
    /// The latest departure from each node that gets back to the root in time, by edges after
    /// the first (`i64::MIN` for none), and the nodes it's set for
    latest: Vec<i64>,
    touched: Vec<u32>,
    on_path: Vec<bool>,
    path: Vec<u32>,
    chosen: Vec<u32>,
    found: Vec<(Vec<u32>, Vec<u32>)>,
}

impl Cycles<'_> {
    fn other(&self, e: u32, node: u32) -> u32 {
        let edge = &self.events.list[e as usize];
        if edge.s == node {
            edge.d
        } else {
            edge.s
        }
    }

    /// Set `latest` for the cycles back to `root` within δ of `t0`, by edges after `t0`: a
    /// search like Dijkstra's backward from the root, latest departure first
    fn set_latest(&mut self, root: u32, t0: i64) {
        for &node in &self.touched {
            self.latest[node as usize] = i64::MIN;
        }
        self.touched.clear();
        let events = self.events;
        let mut heap = BinaryHeap::new();
        // Into the root, the departures are the edges' times (within δ); before another node,
        // they're before its latest departure
        heap.push((i64::MAX, Reverse(root)));
        while let Some((at, Reverse(node))) = heap.pop() {
            if node != root && at < self.latest[node as usize] {
                continue;
            }
            for &e in events.after(&events.into[node as usize], Some(t0)) {
                let t = events.time(e);
                if t >= at || !self.delta.within(t0, t) {
                    break;
                }
                let from = self.other(e, node);
                if from != root && t > self.latest[from as usize] {
                    if self.latest[from as usize] == i64::MIN {
                        self.touched.push(from);
                    }
                    self.latest[from as usize] = t;
                    heap.push((t, Reverse(from)));
                }
            }
        }
    }

    /// Extend the path from its last node after time `t`, closing cycles back to the root
    fn extend(&mut self, t0: i64, t: i64) {
        let events = self.events;
        let (root, node) = (self.path[0], *self.path.last().expect("a path"));
        let least = if events.directed { 2 } else { 3 };
        let length = self.chosen.len() + 1;
        for &e in events.after(&events.out[node as usize], Some(t)) {
            let te = events.time(e);
            if !self.delta.within(t0, te) {
                break;
            }
            let next = self.other(e, node);
            if next == root {
                if length >= least {
                    let mut edges = self.chosen.clone();
                    edges.push(e);
                    self.found.push((self.path.clone(), edges));
                }
            } else if !self.on_path[next as usize]
                && self.latest[next as usize] > te
                && self.max_length.is_none_or(|max| length < max)
            {
                self.on_path[next as usize] = true;
                self.path.push(next);
                self.chosen.push(e);
                self.extend(t0, te);
                self.chosen.pop();
                self.path.pop();
                self.on_path[next as usize] = false;
            }
            if self.limit.is_some_and(|limit| self.found.len() >= limit) {
                return;
            }
        }
    }

    fn run(&mut self) {
        let events = self.events;
        for e in 0..events.list.len() as u32 {
            let edge = events.list[e as usize];
            // On an undirected graph, the first edge is crossed either way
            let ways = [(edge.s, edge.d), (edge.d, edge.s)];
            for &(root, next) in &ways[..if events.directed { 1 } else { 2 }] {
                self.set_latest(root, edge.t);
                if self.latest[next as usize] <= edge.t {
                    continue;
                }
                self.path = vec![root, next];
                self.on_path[root as usize] = true;
                self.on_path[next as usize] = true;
                self.chosen = vec![e];
                self.extend(edge.t, edge.t);
                self.on_path[root as usize] = false;
                self.on_path[next as usize] = false;
                if self.limit.is_some_and(|limit| self.found.len() >= limit) {
                    return;
                }
            }
        }
    }
}

// --- The graph's methods -----------------------------------------------------------------------

impl Graph {
    /// The counts of the 36 motifs of three edges on two or three nodes, in the paper's 6 × 6
    /// grid (row by row), with `delta` in keys (`None` for no limit)
    pub(crate) fn time_motif_counts(
        &self,
        delta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Vec<i64>>> {
        let config = self.configured()?.clone();
        let delta = Delta::new(config.kind, delta)?;
        let events = Events::new(self);
        Ok(motif_counts(&events, delta)
            .iter()
            .map(|row| row.to_vec())
            .collect())
    }

    /// The instances of `pattern`, edges between the pattern's nodes `0..nodes`, at most
    /// `limit` of them, in order of their edges' times (see `MotifRows`)
    pub(crate) fn time_motifs(
        &self,
        py: Python<'_>,
        pattern: Vec<(u32, u32)>,
        nodes: usize,
        delta: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
    ) -> PyResult<MotifRows> {
        let config = self.configured()?.clone();
        let delta = Delta::new(config.kind, delta)?;
        let events = Events::new(self);
        let mut search = Search {
            events: &events,
            delta,
            pattern: &pattern,
            map: vec![NONE; nodes],
            used: vec![false; events.ids.len()],
            chosen: Vec::new(),
            limit,
            found: Vec::new(),
            seen: FxHashSet::default(),
        };
        if limit != Some(0) && !pattern.is_empty() {
            search.step(0);
        }
        let mut rows: MotifRows = Default::default();
        for (map, chosen) in &search.found {
            rows.0.extend(map.iter().map(|&a| events.ids[a as usize]));
            rows.1
                .extend(chosen.iter().map(|&e| events.list[e as usize].eid));
            let (first, last) = (chosen[0], chosen[chosen.len() - 1]);
            rows.2
                .push(key_value(py, config.kind, Some(events.time(first)))?);
            rows.3
                .push(key_value(py, config.kind, Some(events.time(last)))?);
        }
        Ok(rows)
    }

    /// The simple cycles of edges in order of time, within `delta`, of at most `max_length`
    /// edges, at most `limit` of them, in order of their first edges and then of the search
    /// (see `CycleRows`)
    pub(crate) fn time_cycles(
        &self,
        py: Python<'_>,
        delta: Option<&Bound<'_, PyAny>>,
        max_length: Option<usize>,
        limit: Option<usize>,
    ) -> PyResult<CycleRows> {
        let config = self.configured()?.clone();
        let delta = Delta::new(config.kind, delta)?;
        let events = Events::new(self);
        let n = events.ids.len();
        let mut cycles = Cycles {
            events: &events,
            delta,
            max_length,
            limit,
            latest: vec![i64::MIN; n],
            touched: Vec::new(),
            on_path: vec![false; n],
            path: Vec::new(),
            chosen: Vec::new(),
            found: Vec::new(),
        };
        if limit != Some(0) {
            cycles.run();
        }
        let mut rows: CycleRows = Default::default();
        for (path, chosen) in &cycles.found {
            rows.0.push(chosen.len() as u32);
            rows.1.extend(path.iter().map(|&a| events.ids[a as usize]));
            rows.2
                .extend(chosen.iter().map(|&e| events.list[e as usize].eid));
            let (first, last) = (chosen[0], chosen[chosen.len() - 1]);
            rows.3
                .push(key_value(py, config.kind, Some(events.time(first)))?);
            rows.4
                .push(key_value(py, config.kind, Some(events.time(last)))?);
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small random number generator, for the tests
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    const SECOND: [&str; 6] = ["cb", "bc", "ca", "ac", "ba", "ab"];
    const THIRD: [&str; 6] = ["ab", "ba", "ac", "ca", "bc", "cb"];

    /// Each triple of edges in order of time, within δ, on two or three nodes
    fn brute(edges: &[(u32, u32, i64)], delta: i64) -> [[i64; 6]; 6] {
        let mut edges = edges.to_vec();
        edges.sort_by_key(|e| e.2);
        let mut grid = [[0; 6]; 6];
        let n = edges.len();
        for i in 0..n {
            for j in i + 1..n {
                for k in j + 1..n {
                    let (a, b, c) = (edges[i], edges[j], edges[k]);
                    if !(a.2 < b.2 && b.2 < c.2) || c.2 - a.2 > delta {
                        continue;
                    }
                    let mut names: Vec<u32> = Vec::new();
                    let mut name = |x: u32| match names.iter().position(|&y| y == x) {
                        Some(p) => p,
                        None => {
                            names.push(x);
                            names.len() - 1
                        }
                    };
                    let text: Vec<String> = [a, b, c]
                        .iter()
                        .map(|e| {
                            let (s, d) = (name(e.0), name(e.1));
                            format!("{}{}", (b'a' + s as u8) as char, (b'a' + d as u8) as char)
                        })
                        .collect();
                    if text.iter().any(|t| t.contains(|ch: char| ch > 'c')) {
                        continue;
                    }
                    let row = SECOND.iter().position(|s| *s == text[1]).unwrap();
                    let col = THIRD.iter().position(|s| *s == text[2]).unwrap();
                    grid[row][col] += 1;
                }
            }
        }
        grid
    }

    fn events(n: u32, edges: &[(u32, u32, i64)], directed: bool) -> Events {
        let mut list: Vec<Event> = edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.0 != e.1)
            .map(|(i, e)| Event {
                t: e.2,
                eid: i as u64,
                s: e.0,
                d: e.1,
            })
            .collect();
        list.sort_unstable_by_key(|e| (e.t, e.eid));
        let (mut out, mut into) = (vec![Vec::new(); n as usize], vec![Vec::new(); n as usize]);
        let mut pairs: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
        for (i, e) in list.iter().enumerate() {
            let i = i as u32;
            out[e.s as usize].push(i);
            into[e.d as usize].push(i);
            if !directed {
                out[e.d as usize].push(i);
                into[e.s as usize].push(i);
            }
            let key = if directed {
                (e.s, e.d)
            } else {
                (e.s.min(e.d), e.s.max(e.d))
            };
            pairs.entry(key).or_default().push(i);
        }
        Events {
            ids: (0..n as u64).collect(),
            list,
            out,
            into,
            pairs,
            directed,
        }
    }

    #[test]
    fn counts_match_brute_force_with_ties() {
        let mut rng = Rng(88172645463325252);
        for trial in 0..300 {
            let n = 3 + rng.below(5) as u32;
            let m = 3 + rng.below(30) as usize;
            // Few times, so that many edges share one
            let span = 2 + rng.below(25) as i64;
            let edges: Vec<(u32, u32, i64)> = (0..m)
                .map(|_| {
                    (
                        rng.below(n as u64) as u32,
                        rng.below(n as u64) as u32,
                        rng.below(span as u64) as i64,
                    )
                })
                .collect();
            let delta = rng.below(span as u64 + 2) as i64;
            let got = motif_counts(&events(n, &edges, true), Delta::Int(delta as i128));
            let loopless: Vec<_> = edges.iter().copied().filter(|e| e.0 != e.1).collect();
            assert_eq!(
                got,
                brute(&loopless, delta),
                "trial {trial}: {edges:?} δ={delta}"
            );
        }
    }

    #[test]
    fn sequences_skip_ties() {
        // Three edges at one time, then one later: no sequence of three in order
        let edges = [(0, 0), (0, 0), (0, 0), (1, 0)];
        assert_eq!(sequences(&edges, 1, Delta::Any), vec![0]);
        let edges = [(0, 0), (1, 0), (1, 0), (2, 0)];
        assert_eq!(sequences(&edges, 1, Delta::Any), vec![2]);
        assert_eq!(sequences(&edges, 1, Delta::Int(1)), vec![0]);
    }
}
