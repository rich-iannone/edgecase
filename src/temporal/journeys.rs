//! Journeys that respect time: the earliest arrival at each node from a source, the latest
//! departure from each node to a target, and one journey between two nodes that arrives
//! earliest, leaves latest, takes the least time or crosses the fewest edges.
//!
//! A journey crosses edges one after another in time. An event at `t` departs and arrives at
//! `t`, a transit span departs at its start and arrives at its end (the end given), and a
//! presence span can be crossed at any moment it's present, arriving as it departs. Between
//! arriving at a node at `a` and leaving it at `d`, the wait `d - a` is at least `min_wait` and
//! at most `max_wait`, and with `strict`, `d` is after `a`. Keys are discrete (microseconds,
//! days, numbers, consecutive floats or stages), so a presence span `[s, e)` can be crossed at
//! any key from `s` to `e - 1`.
//!
//! Without `max_wait`, arriving earlier never hurts, so a node's earliest arrival (or latest
//! departure) is final when a Dijkstra-like search first reaches it, and the edges it's reached
//! by form a tree. With `max_wait`, a later arrival can catch an edge that an earlier one
//! misses, so the searches are over `(node, time)` states.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{bound_val, float_key, key_float, key_value, lower, upper, TimeConfig, TimeKind};
use crate::graph::Graph;

/// No bound: a time after (or before) every key
const INF: i128 = i128::MAX;
const NEG: i128 = i128::MIN;

/// No state or node
const NONE: u32 = u32::MAX;

/// For each node reached, other than the one the search starts from: its ID, its time (the
/// earliest arrival, or the latest departure), the edges of the journey and the edge it's
/// reached by (the journey's last, or its first)
pub(crate) type JourneyRows = (Vec<u64>, Vec<PyObject>, Vec<u32>, Vec<u64>);

/// The edges of a journey, in order: their IDs, the nodes they're crossed from and to, and the
/// departures and arrivals
pub(crate) type JourneyHops = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<PyObject>, Vec<PyObject>);

const PRESENCE_WAITS: &str = "max_wait= isn't available yet for journeys over presence spans \
                              (span='transit' treats each span as a trip from its start to its \
                              end)";
const PRESENCE_FASTEST: &str = "objective='fastest' isn't available yet for journeys over \
                                presence spans (span='transit' treats each span as a trip from its \
                                start to its end)";

// --- Waits ------------------------------------------------------------------------------------

/// The departures allowed after an arrival: the wait between them is at least `min` and at most
/// `max`
#[derive(Clone, Copy, Debug)]
enum Gap {
    /// Integer keys, with `min` raised to 1 when departures must be after arrivals
    Int { min: i128, max: Option<i128> },
    /// Float keys, whose wait is the difference of their floats
    Float {
        strict: bool,
        min: f64,
        max: Option<f64>,
    },
}

/// The keys of -infinity and +infinity, the least and greatest float keys
fn least_float() -> i128 {
    float_key(f64::NEG_INFINITY) as i128
}

fn greatest_float() -> i128 {
    float_key(f64::INFINITY) as i128
}

/// The wait from float key `a` to float key `d` (`a <= d`)
fn float_wait(a: i128, d: i128) -> f64 {
    if a == d {
        0.0
    } else {
        key_float(d as i64) - key_float(a as i64)
    }
}

/// The least key from `lo` to `hi` where `holds` is true, where it's false and then true over the
/// range, searching out from `guess` (`hi + 1` if it's never true)
fn first_true(lo: i128, hi: i128, guess: i128, holds: impl Fn(i128) -> bool) -> i128 {
    if lo > hi {
        return hi + 1;
    }
    let guess = guess.clamp(lo, hi);
    // `bad` is a key where it's false (or `lo - 1`) and `good` one where it's true (or `hi + 1`)
    let (mut bad, mut good);
    let mut step = 1;
    if holds(guess) {
        good = guess;
        loop {
            let probe = good - step;
            if probe < lo {
                bad = lo - 1;
                break;
            }
            if !holds(probe) {
                bad = probe;
                break;
            }
            good = probe;
            step *= 2;
        }
    } else {
        bad = guess;
        loop {
            let probe = bad + step;
            if probe > hi {
                good = hi + 1;
                break;
            }
            if holds(probe) {
                good = probe;
                break;
            }
            bad = probe;
            step *= 2;
        }
    }
    while good - bad > 1 {
        let mid = bad + (good - bad) / 2;
        if holds(mid) {
            good = mid;
        } else {
            bad = mid;
        }
    }
    good
}

impl Gap {
    /// The earliest departure after arriving at `a`
    fn lower(self, a: i128) -> i128 {
        if a == INF || a == NEG {
            return a;
        }
        match self {
            Gap::Int { min, .. } => a + min,
            Gap::Float { strict, min, .. } => {
                let first = a + strict as i128;
                if min <= 0.0 {
                    return first;
                }
                let guess = float_key(key_float(a as i64) + min) as i128;
                let d = first_true(a, greatest_float(), guess, |d| float_wait(a, d) >= min);
                if d > greatest_float() {
                    INF
                } else {
                    d.max(first)
                }
            }
        }
    }

    /// The latest departure after arriving at `a`
    fn upper(self, a: i128) -> i128 {
        if a == INF || a == NEG {
            return a;
        }
        match self {
            Gap::Int { max: None, .. } | Gap::Float { max: None, .. } => INF,
            Gap::Int { max: Some(max), .. } => a + max,
            Gap::Float { max: Some(max), .. } => {
                let guess = float_key(key_float(a as i64) + max) as i128;
                first_true(a, greatest_float(), guess, |d| float_wait(a, d) > max) - 1
            }
        }
    }

    /// The latest arrival that can depart at `d` or later (`lower()` is at most `d`)
    fn back_lower(self, d: i128) -> i128 {
        if d == INF || d == NEG {
            return d;
        }
        match self {
            Gap::Int { min, .. } => d - min,
            Gap::Float { strict, min, .. } => {
                let last = d - strict as i128;
                if min <= 0.0 {
                    return last;
                }
                let guess = float_key(key_float(d as i64) - min) as i128;
                let a = first_true(least_float(), d, guess, |a| float_wait(a, d) < min) - 1;
                if a < least_float() {
                    NEG
                } else {
                    a.min(last)
                }
            }
        }
    }

    /// The earliest arrival that can still depart at `d` (`upper()` is at least `d`)
    fn back_upper(self, d: i128) -> i128 {
        if d == INF || d == NEG {
            return d;
        }
        match self {
            Gap::Int { max: None, .. } | Gap::Float { max: None, .. } => NEG,
            Gap::Int { max: Some(max), .. } => d - max,
            Gap::Float { max: Some(max), .. } => {
                let guess = float_key(key_float(d as i64) - max) as i128;
                first_true(least_float(), d, guess, |a| float_wait(a, d) <= max)
            }
        }
    }

    fn has_max(self) -> bool {
        matches!(
            self,
            Gap::Int { max: Some(_), .. } | Gap::Float { max: Some(_), .. }
        )
    }
}

// --- The edges as hops -------------------------------------------------------------------------

/// An edge crossed one way: from `tail`, departing at a key from `lo` to `hi`, to `head`,
/// arriving at `arr` (or, for a presence span, as it departs, which `arr` of `None` means)
#[derive(Clone, Copy, Debug)]
struct Hop {
    lo: i128,
    hi: i128,
    arr: Option<i128>,
    eid: u64,
    tail: u32,
    head: u32,
}

impl Hop {
    /// The arrival, or for a presence span, the latest
    fn last_arrival(&self) -> i128 {
        self.arr.unwrap_or(self.hi)
    }

    /// The earliest crossing that departs from `d_lo` to `d_hi` and arrives from `a_lo` to
    /// `a_hi`, as `(departure, arrival)`
    fn earliest(&self, d_lo: i128, d_hi: i128, a_lo: i128, a_hi: i128) -> Option<(i128, i128)> {
        match self.arr {
            Some(arr) => (d_lo <= self.lo && self.lo <= d_hi && a_lo <= arr && arr <= a_hi)
                .then_some((self.lo, arr)),
            None => {
                let t = self.lo.max(d_lo).max(a_lo);
                (t <= self.hi.min(d_hi).min(a_hi)).then_some((t, t))
            }
        }
    }

    /// The latest such crossing
    fn latest(&self, d_lo: i128, d_hi: i128, a_lo: i128, a_hi: i128) -> Option<(i128, i128)> {
        match self.arr {
            Some(_) => self.earliest(d_lo, d_hi, a_lo, a_hi),
            None => {
                let t = self.hi.min(d_hi).min(a_hi);
                (t >= self.lo.max(d_lo).max(a_lo)).then_some((t, t))
            }
        }
    }
}

/// The timed edges as hops between the nodes, numbered `0..n` in ID order, grouped by tail
/// (`out`) and by head (`into`)
struct Net {
    ids: Vec<u64>,
    hops: Vec<Hop>,
    /// Hop indices by tail: those of node `i` are `out[out_at[i]..out_at[i + 1]]`
    out_at: Vec<u32>,
    out: Vec<u32>,
    into_at: Vec<u32>,
    into: Vec<u32>,
    /// The first and last keys at which each node exists (`NEG` and `INF` for no bound)
    life: Vec<(i128, i128)>,
    /// Whether any hop is a presence span's
    presence: bool,
}

impl Net {
    fn new(graph: &Graph, config: &TimeConfig, respect_nodes: bool) -> Net {
        let mut ids: Vec<u64> = graph.nodes.keys().copied().collect();
        ids.sort_unstable();
        let n = ids.len();
        let top = ids.last().map_or(0, |&id| id as usize);
        // Node IDs are mostly dense, so a table maps them unless they're spread too thin
        let table: Option<Vec<u32>> = (top < 4 * n + 1024).then(|| {
            let mut table = vec![NONE; top + 1];
            for (i, &id) in ids.iter().enumerate() {
                table[id as usize] = i as u32;
            }
            table
        });
        let map: FxHashMap<u64, u32> = match table {
            Some(_) => FxHashMap::default(),
            None => ids
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i as u32))
                .collect(),
        };
        let index = |id: u64| match &table {
            Some(table) => table[id as usize],
            None => map[&id],
        };
        let unit = config.end_unit() as i128;
        let mut hops = Vec::with_capacity(graph.edges.len());
        let mut presence = false;
        for edge in &graph.edges {
            let Some(time) = &edge.time else { continue };
            let Some(start) = time.start else { continue };
            let start = start as i128;
            let (hi, arr) = if time.is_event() {
                (start, Some(start))
            } else if config.transit {
                // A transit span has an end, and arrives at the end given
                let Some(end) = time.end else { continue };
                (start, Some(end as i128 - unit))
            } else {
                presence = true;
                (time.end.map_or(INF, |end| end as i128 - 1), None)
            };
            let (tail, head) = (index(edge.source), index(edge.target));
            let hop = Hop {
                lo: start,
                hi,
                arr,
                eid: edge.id,
                tail,
                head,
            };
            hops.push(hop);
            if !graph.directed && tail != head {
                hops.push(Hop {
                    tail: head,
                    head: tail,
                    ..hop
                });
            }
        }
        let (out_at, out) = group(n, &hops, |h| h.tail);
        let (into_at, into) = group(n, &hops, |h| h.head);
        let mut life = vec![(NEG, INF); n];
        if respect_nodes && config.node_time.is_some() {
            for (i, id) in ids.iter().enumerate() {
                if let Some(t) = graph.nodes[id].time.as_ref() {
                    life[i] = (
                        t.start.map_or(NEG, |s| s as i128),
                        t.end.map_or(INF, |e| e as i128 - 1),
                    );
                }
            }
        }
        Net {
            ids,
            hops,
            out_at,
            out,
            into_at,
            into,
            life,
            presence,
        }
    }

    fn node(&self, id: u64) -> PyResult<u32> {
        match self.ids.binary_search(&id) {
            Ok(i) => Ok(i as u32),
            Err(_) => Err(PyValueError::new_err(format!(
                "node {id} isn't in the graph"
            ))),
        }
    }

    fn leaving(&self, u: u32) -> &[u32] {
        &self.out[self.out_at[u as usize] as usize..self.out_at[u as usize + 1] as usize]
    }

    fn arriving(&self, w: u32) -> &[u32] {
        &self.into[self.into_at[w as usize] as usize..self.into_at[w as usize + 1] as usize]
    }

    /// Sort each node's hops by departure and by arrival, for the searches over states
    fn sort(&mut self) {
        let hops = &self.hops;
        for i in 0..self.ids.len() {
            let (a, b) = (self.out_at[i] as usize, self.out_at[i + 1] as usize);
            self.out[a..b].sort_unstable_by_key(|&h| (hops[h as usize].lo, hops[h as usize].eid));
            let (a, b) = (self.into_at[i] as usize, self.into_at[i + 1] as usize);
            self.into[a..b].sort_unstable_by_key(|&h| {
                let hop = &hops[h as usize];
                (hop.last_arrival(), hop.eid)
            });
        }
    }
}

/// The hops' indices grouped by the node `by` gives, in the order of the hops, and where each
/// node's group starts
fn group(n: usize, hops: &[Hop], by: impl Fn(&Hop) -> u32) -> (Vec<u32>, Vec<u32>) {
    let mut at = vec![0u32; n + 1];
    for hop in hops {
        at[by(hop) as usize + 1] += 1;
    }
    for i in 0..n {
        at[i + 1] += at[i];
    }
    let mut next = at.clone();
    let mut order = vec![0u32; hops.len()];
    for (i, hop) in hops.iter().enumerate() {
        let slot = &mut next[by(hop) as usize];
        order[*slot as usize] = i as u32;
        *slot += 1;
    }
    (at, order)
}

// --- Searches ----------------------------------------------------------------------------------

/// A hop of a journey found by a search, reaching `node` (forward, the hop's head; backward, its
/// tail) at `time` (its arrival, or its departure) after `hops` hops, and `parent`, the step
/// before it (forward) or after it (backward), or `NONE` at the search's root
#[derive(Clone, Copy, Debug)]
struct Step {
    node: u32,
    time: i128,
    hops: u32,
    hop: u32,
    dep: i128,
    arr: i128,
    parent: u32,
}

/// The limits on journeys: the waits between hops, the earliest departure from the source and
/// the latest arrival at the target
#[derive(Clone, Copy, Debug)]
struct Limits {
    gap: Gap,
    start: i128,
    deadline: i128,
}

/// What a search finds: the steps, and the first (best) step at each node, or `NONE`
struct Found {
    steps: Vec<Step>,
    first: Vec<u32>,
}

impl Found {
    fn new(n: usize) -> Found {
        Found {
            steps: Vec::new(),
            first: vec![NONE; n],
        }
    }

    fn add(&mut self, step: Step, root: u32) -> u32 {
        let index = self.steps.len() as u32;
        self.steps.push(step);
        if step.node != root && self.first[step.node as usize] == NONE {
            self.first[step.node as usize] = index;
        }
        index
    }

    /// The steps from the root to `node` (forward) or from `node` to the root (backward), in
    /// the order the journey takes them
    fn chain(&self, node: u32, forward: bool) -> Vec<Step> {
        let mut out = Vec::new();
        let mut at = self.first[node as usize];
        while at != NONE {
            let step = self.steps[at as usize];
            out.push(step);
            at = step.parent;
        }
        if forward {
            out.reverse();
        }
        out
    }
}

/// A candidate step on a search's heap, ordered so the heap's greatest is the best: forward, the
/// earliest arrival, backward, the latest departure, then the fewest hops and the least edge ID
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Entry {
    key: (i128, Reverse<u32>, Reverse<u64>),
    node: u32,
    hop: u32,
    other: i128,
    parent: u32,
}

/// The earliest arrival at each node from `root`, departing from `limits.start` on, or with
/// `stop`, until that node is reached
fn forward(net: &Net, limits: Limits, root: u32, stop: Option<u32>) -> Found {
    let states = limits.gap.has_max();
    let mut found = Found::new(net.ids.len());
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    let mut done = vec![false; net.ids.len()];
    done[root as usize] = true;
    let mut best: Vec<(i128, u32, u64)> = vec![(INF, u32::MAX, u64::MAX); net.ids.len()];
    let mut seen: FxHashSet<(u32, i128)> = FxHashSet::default();
    let relax = |heap: &mut BinaryHeap<Entry>,
                 best: &mut Vec<(i128, u32, u64)>,
                 seen: &FxHashSet<(u32, i128)>,
                 done: &[bool],
                 u: u32,
                 at: Option<i128>,
                 hops: u32,
                 parent: u32| {
        let (mut d_lo, mut d_hi) = match at {
            None => (limits.start, INF),
            Some(a) => (limits.gap.lower(a), limits.gap.upper(a)),
        };
        let life = net.life[u as usize];
        d_lo = d_lo.max(life.0);
        d_hi = d_hi.min(life.1);
        if d_lo > d_hi {
            return;
        }
        let mut list = net.leaving(u);
        if states {
            // Sorted by departure, and all events or transit spans
            let from = list.partition_point(|&h| net.hops[h as usize].lo < d_lo);
            list = &list[from..];
        }
        for &h in list {
            let hop = &net.hops[h as usize];
            if states && hop.lo > d_hi {
                break;
            }
            let v = hop.head as usize;
            if !states && done[v] {
                continue;
            }
            let life = net.life[v];
            let Some((dep, arr)) = hop.earliest(d_lo, d_hi, life.0, life.1.min(limits.deadline))
            else {
                continue;
            };
            if states {
                if seen.contains(&(hop.head, arr)) {
                    continue;
                }
            } else {
                let key = (arr, hops + 1, hop.eid);
                if key >= best[v] {
                    continue;
                }
                best[v] = key;
            }
            heap.push(Entry {
                key: (-arr, Reverse(hops + 1), Reverse(hop.eid)),
                node: hop.head,
                hop: h,
                other: dep,
                parent,
            });
        }
    };
    relax(&mut heap, &mut best, &seen, &done, root, None, 0, NONE);
    while let Some(entry) = heap.pop() {
        let arr = -entry.key.0;
        let v = entry.node;
        if states {
            if !seen.insert((v, arr)) {
                continue;
            }
        } else if done[v as usize] {
            continue;
        }
        done[v as usize] = true;
        let hops = entry.key.1 .0;
        let index = found.add(
            Step {
                node: v,
                time: arr,
                hops,
                hop: entry.hop,
                dep: entry.other,
                arr,
                parent: entry.parent,
            },
            root,
        );
        if stop == Some(v) {
            break;
        }
        relax(
            &mut heap,
            &mut best,
            &seen,
            &done,
            v,
            Some(arr),
            hops,
            index,
        );
    }
    found
}

/// The latest departure from each node that reaches `root` by `limits.deadline`, departing from
/// `limits.start` on, or with `stop`, until that node is reached
fn backward(net: &Net, limits: Limits, root: u32, stop: Option<u32>) -> Found {
    let states = limits.gap.has_max();
    let mut found = Found::new(net.ids.len());
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    let mut done = vec![false; net.ids.len()];
    done[root as usize] = true;
    let mut best: Vec<(i128, u32, u64)> = vec![(NEG, u32::MAX, u64::MAX); net.ids.len()];
    let mut seen: FxHashSet<(u32, i128)> = FxHashSet::default();
    // From `w`, departed at `at` (`None` at the root), back along the hops into it
    let relax = |heap: &mut BinaryHeap<Entry>,
                 best: &mut Vec<(i128, u32, u64)>,
                 seen: &FxHashSet<(u32, i128)>,
                 done: &[bool],
                 w: u32,
                 at: Option<i128>,
                 hops: u32,
                 parent: u32| {
        let life = net.life[w as usize];
        let (mut a_lo, mut a_hi) = match at {
            None => (NEG, limits.deadline),
            Some(d) if states => (limits.gap.back_upper(d), limits.gap.back_lower(d)),
            Some(d) => (NEG, limits.gap.back_lower(d)),
        };
        a_lo = a_lo.max(life.0);
        a_hi = a_hi.min(life.1);
        if a_lo > a_hi {
            return;
        }
        let mut list = net.arriving(w);
        if states {
            // Sorted by arrival, and all events or transit spans
            let from = list.partition_point(|&h| net.hops[h as usize].last_arrival() < a_lo);
            list = &list[from..];
        }
        for &h in list {
            let hop = &net.hops[h as usize];
            if states && hop.last_arrival() > a_hi {
                break;
            }
            let u = hop.tail as usize;
            if !states && done[u] {
                continue;
            }
            let life = net.life[u];
            let Some((dep, arr)) = hop.latest(limits.start.max(life.0), life.1, a_lo, a_hi) else {
                continue;
            };
            if states {
                if seen.contains(&(hop.tail, dep)) {
                    continue;
                }
            } else {
                let key = (dep, hops + 1, hop.eid);
                let old = best[u];
                if (Reverse(key.0), key.1, key.2) >= (Reverse(old.0), old.1, old.2) {
                    continue;
                }
                best[u] = key;
            }
            heap.push(Entry {
                key: (dep, Reverse(hops + 1), Reverse(hop.eid)),
                node: hop.tail,
                hop: h,
                other: arr,
                parent,
            });
        }
    };
    relax(&mut heap, &mut best, &seen, &done, root, None, 0, NONE);
    while let Some(entry) = heap.pop() {
        let dep = entry.key.0;
        let u = entry.node;
        if states {
            if !seen.insert((u, dep)) {
                continue;
            }
        } else if done[u as usize] {
            continue;
        }
        done[u as usize] = true;
        let hops = entry.key.1 .0;
        let index = found.add(
            Step {
                node: u,
                time: dep,
                hops,
                hop: entry.hop,
                dep,
                arr: entry.other,
                parent: entry.parent,
            },
            root,
        );
        if stop == Some(u) {
            break;
        }
        relax(
            &mut heap,
            &mut best,
            &seen,
            &done,
            u,
            Some(dep),
            hops,
            index,
        );
    }
    found
}

/// The journey from `source` to `target` with the fewest hops, arriving as early as those can
/// (ties go to the least edge ID), or `None`
fn fewest_hops(net: &Net, limits: Limits, source: u32, target: u32) -> Option<Vec<Step>> {
    let states = limits.gap.has_max();
    let mut found = Found::new(net.ids.len());
    // Without `max_wait`, each round keeps the earliest arrival at each node in so many hops;
    // with it, each round finds the states first reached in so many hops
    let mut earliest = vec![INF; net.ids.len()];
    let mut last = vec![NONE; net.ids.len()];
    let mut seen: FxHashSet<(u32, i128)> = FxHashSet::default();
    // (node, arrival at it, the step it was reached by, or NONE at the source)
    let mut frontier: Vec<(u32, Option<i128>, u32)> = vec![(source, None, NONE)];
    let mut round = 0u32;
    while !frontier.is_empty() {
        round += 1;
        // (node, arrival) -> (edge ID, hop, departure, parent), the least edge ID winning
        let mut next: FxHashMap<(u32, i128), (u64, u32, i128, u32)> = FxHashMap::default();
        for &(u, at, parent) in &frontier {
            let (mut d_lo, mut d_hi) = match at {
                None => (limits.start, INF),
                Some(a) => (limits.gap.lower(a), limits.gap.upper(a)),
            };
            let life = net.life[u as usize];
            d_lo = d_lo.max(life.0);
            d_hi = d_hi.min(life.1);
            if d_lo > d_hi {
                continue;
            }
            for &h in net.leaving(u) {
                let hop = &net.hops[h as usize];
                if hop.head == source {
                    continue;
                }
                let life = net.life[hop.head as usize];
                let a_hi = life.1.min(limits.deadline);
                let Some((dep, arr)) = hop.earliest(d_lo, d_hi, life.0, a_hi) else {
                    continue;
                };
                if states {
                    if seen.contains(&(hop.head, arr)) {
                        continue;
                    }
                } else if arr >= earliest[hop.head as usize] {
                    continue;
                }
                let entry = next
                    .entry((hop.head, arr))
                    .or_insert((u64::MAX, NONE, 0, NONE));
                if (hop.eid, parent) < (entry.0, entry.3) {
                    *entry = (hop.eid, h, dep, parent);
                }
            }
        }
        let mut reached: Vec<((u32, i128), (u64, u32, i128, u32))> = next.into_iter().collect();
        reached.sort_unstable_by_key(|&((v, arr), (eid, ..))| (arr, eid, v));
        frontier = Vec::new();
        for ((v, arr), (_, h, dep, parent)) in reached {
            if !states && arr >= earliest[v as usize] {
                continue; // a later arrival than one found in this round
            }
            let step = Step {
                node: v,
                time: arr,
                hops: round,
                hop: h,
                dep,
                arr,
                parent,
            };
            let index = found.steps.len() as u32;
            found.steps.push(step);
            if v == target {
                found.first[v as usize] = index;
                return Some(found.chain(target, true));
            }
            if states {
                seen.insert((v, arr));
            } else {
                earliest[v as usize] = arr;
                last[v as usize] = index;
            }
            frontier.push((v, Some(arr), index));
        }
        if !states {
            // Each node goes on with its earliest arrival in this round
            frontier.retain(|&(v, _, index)| last[v as usize] == index);
        }
    }
    None
}

/// The journey from `source` to `target` that takes the least time (ties go to the earliest
/// arrival), or `None`: the earliest arrival from each departure on, and the latest departure
/// that makes it, until no journey is left
fn fastest(
    net: &Net,
    limits: Limits,
    source: u32,
    target: u32,
    kind: TimeKind,
) -> Option<Vec<Step>> {
    let length = |dep: i128, arr: i128| match kind {
        TimeKind::Float => (0, float_wait(dep, arr)),
        _ => (arr - dep, 0.0),
    };
    let mut best: Option<((i128, f64), i128)> = None;
    let mut from = limits.start;
    loop {
        let ahead = forward(
            net,
            Limits {
                start: from,
                ..limits
            },
            source,
            Some(target),
        );
        let at = ahead.first[target as usize];
        if at == NONE {
            break;
        }
        let arr = ahead.steps[at as usize].time;
        let back = Limits {
            start: from,
            deadline: arr,
            ..limits
        };
        let behind = backward(net, back, target, Some(source));
        let at = behind.first[source as usize];
        if at == NONE {
            break; // not reached: the backward search finds the journey the forward one did
        }
        let dep = behind.steps[at as usize].time;
        let took = length(dep, arr);
        if best.is_none_or(|(least, _)| took < least) {
            best = Some((took, dep));
        }
        if dep >= INF - 1 {
            break;
        }
        from = dep + 1;
    }
    let (_, dep) = best?;
    let found = forward(
        net,
        Limits {
            start: dep,
            ..limits
        },
        source,
        Some(target),
    );
    Some(found.chain(target, true))
}

// --- The graph's methods -------------------------------------------------------------------------

/// A key as an `i64`, or `None` for no bound
fn shown(time: i128) -> Option<i64> {
    i64::try_from(time).ok()
}

impl Graph {
    /// The time configuration, the hops, and the limits from the options as Python gives them
    /// (`min_wait`/`max_wait` in keys: whole numbers, or floats for float times)
    #[allow(clippy::too_many_arguments)]
    fn journey_setup(
        &self,
        start: Option<&Bound<'_, PyAny>>,
        deadline: Option<&Bound<'_, PyAny>>,
        strict: bool,
        min_wait: Option<&Bound<'_, PyAny>>,
        max_wait: Option<&Bound<'_, PyAny>>,
        respect_nodes: bool,
    ) -> PyResult<(Arc<TimeConfig>, Net, Limits)> {
        let config = self.configured()?.clone();
        let kind = config.kind;
        let gap = match kind {
            TimeKind::Float => Gap::Float {
                strict,
                min: min_wait.map(|w| w.extract()).transpose()?.unwrap_or(0.0),
                max: max_wait.map(|w| w.extract()).transpose()?,
            },
            _ => {
                let min: i64 = min_wait.map(|w| w.extract()).transpose()?.unwrap_or(0);
                let max: Option<i64> = max_wait.map(|w| w.extract()).transpose()?;
                Gap::Int {
                    min: (min as i128).max(strict as i128),
                    max: max.map(|m| m as i128),
                }
            }
        };
        let limits = Limits {
            gap,
            start: match start {
                Some(start) => lower(kind, bound_val(start)?, false),
                None => NEG,
            },
            deadline: match deadline {
                Some(deadline) => upper(kind, bound_val(deadline)?, true),
                None => INF,
            },
        };
        let mut net = Net::new(self, &config, respect_nodes);
        if gap.has_max() {
            if net.presence {
                return Err(PyNotImplementedError::new_err(PRESENCE_WAITS));
            }
            net.sort();
        }
        Ok((config, net, limits))
    }

    /// The earliest arrival at each node from `node` (`forward`), or the latest departure from
    /// each node to it, by journeys within the limits; see `JourneyRows`. The rows are in order
    /// of arrival, or of departure, latest first (with no bound first), then of hops, edge ID
    /// and node ID.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn time_journeys(
        &self,
        py: Python<'_>,
        node: u64,
        forward_in_time: bool,
        start: Option<&Bound<'_, PyAny>>,
        deadline: Option<&Bound<'_, PyAny>>,
        strict: bool,
        min_wait: Option<&Bound<'_, PyAny>>,
        max_wait: Option<&Bound<'_, PyAny>>,
        respect_nodes: bool,
    ) -> PyResult<JourneyRows> {
        let (config, net, limits) =
            self.journey_setup(start, deadline, strict, min_wait, max_wait, respect_nodes)?;
        let root = net.node(node)?;
        let found = match forward_in_time {
            true => forward(&net, limits, root, None),
            false => backward(&net, limits, root, None),
        };
        let mut rows: Vec<Step> = found
            .first
            .iter()
            .filter(|&&at| at != NONE)
            .map(|&at| found.steps[at as usize])
            .collect();
        let eid = |step: &Step| net.hops[step.hop as usize].eid;
        let id = |step: &Step| net.ids[step.node as usize];
        match forward_in_time {
            true => rows.sort_unstable_by_key(|s| (s.time, s.hops, eid(s), id(s))),
            false => rows.sort_unstable_by_key(|s| (Reverse(s.time), s.hops, eid(s), id(s))),
        }
        let mut out: JourneyRows = Default::default();
        for step in &rows {
            out.0.push(id(step));
            out.1.push(key_value(py, config.kind, shown(step.time))?);
            out.2.push(step.hops);
            out.3.push(eid(step));
        }
        Ok(out)
    }

    /// One journey from `source` to `target` within the limits, with `objective` one of
    /// `"earliest"`, `"latest"`, `"fastest"` and `"fewest_hops"`; see `JourneyHops`. It has no
    /// hops if there's no journey, or if the source is the target.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn time_journey(
        &self,
        py: Python<'_>,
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
        let (config, net, limits) =
            self.journey_setup(start, deadline, strict, min_wait, max_wait, respect_nodes)?;
        let (s, t) = (net.node(source)?, net.node(target)?);
        let steps = if s == t {
            Vec::new()
        } else {
            match objective {
                "earliest" => forward(&net, limits, s, Some(t)).chain(t, true),
                "latest" => backward(&net, limits, t, Some(s)).chain(s, false),
                "fewest_hops" => fewest_hops(&net, limits, s, t).unwrap_or_default(),
                "fastest" => {
                    if net.presence {
                        return Err(PyNotImplementedError::new_err(PRESENCE_FASTEST));
                    }
                    fastest(&net, limits, s, t, config.kind).unwrap_or_default()
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "objective={objective:?} isn't an objective"
                    )))
                }
            }
        };
        let mut out: JourneyHops = Default::default();
        for step in &steps {
            let hop = &net.hops[step.hop as usize];
            out.0.push(hop.eid);
            out.1.push(net.ids[hop.tail as usize]);
            out.2.push(net.ids[hop.head as usize]);
            out.3.push(key_value(py, config.kind, shown(step.dep))?);
            out.4.push(key_value(py, config.kind, shown(step.arr))?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ints(min: i128, max: Option<i128>) -> Gap {
        Gap::Int { min, max }
    }

    #[test]
    fn integer_gaps() {
        let gap = ints(2, Some(5));
        assert_eq!((gap.lower(10), gap.upper(10)), (12, 15));
        assert_eq!((gap.back_lower(12), gap.back_upper(12)), (10, 7));
        let open = ints(0, None);
        assert_eq!((open.upper(3), open.back_upper(3)), (INF, NEG));
        assert_eq!((open.lower(INF), open.back_lower(INF)), (INF, INF));
    }

    #[test]
    fn float_gaps_are_exact() {
        let key = |x: f64| float_key(x) as i128;
        let gap = Gap::Float {
            strict: false,
            min: 0.1,
            max: Some(0.3),
        };
        for &a in &[0.0, 0.7, -3.2, 1e6, 1e-9] {
            let lo = gap.lower(key(a));
            assert!(float_wait(key(a), lo) >= 0.1);
            assert!(float_wait(key(a), lo - 1) < 0.1);
            let hi = gap.upper(key(a));
            assert!(float_wait(key(a), hi) <= 0.3);
            assert!(float_wait(key(a), hi + 1) > 0.3);
            // The backward bounds undo the forward ones
            assert!(gap.lower(gap.back_lower(lo)) <= lo);
            assert!(gap.lower(gap.back_lower(lo) + 1) > lo);
            assert!(gap.upper(gap.back_upper(hi)) >= hi);
            assert!(gap.upper(gap.back_upper(hi) - 1) < hi);
        }
        let strict = Gap::Float {
            strict: true,
            min: 0.0,
            max: None,
        };
        assert_eq!(strict.lower(key(1.5)), key(1.5) + 1);
        assert_eq!(strict.back_lower(key(1.5)), key(1.5) - 1);
        // Nothing comes 1 after +infinity
        let one = Gap::Float {
            strict: false,
            min: 1.0,
            max: None,
        };
        assert_eq!(one.lower(key(f64::INFINITY)), INF);
        assert_eq!(
            one.lower(key(f64::NEG_INFINITY)),
            key(f64::NEG_INFINITY) + 1
        );
    }

    #[test]
    fn first_true_finds_the_boundary() {
        for guess in [-50, 0, 7, 8, 100] {
            assert_eq!(first_true(-10, 20, guess, |x| x >= 8), 8);
            assert_eq!(first_true(-10, 20, guess, |x| x >= 99), 21);
            assert_eq!(first_true(-10, 20, guess, |_| true), -10);
        }
    }
}
