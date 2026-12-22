//! A compact adjacency for inner loops, and breadth-first searches from every node over it.
//!
//! `Graph` keeps its neighbor lists in a hash map keyed by node ID, so each step of a search
//! pays for a hash lookup and the lists sit apart in memory. `Csr` numbers the nodes 0..n
//! (in ascending ID order) and packs every neighbor list into one array, the compressed
//! sparse row layout.

use crate::graph::Graph;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Nodes per parallel task when building a `Csr`
const RUN: usize = 4096;

/// The position of each node ID in the ascending list of them
pub(crate) enum Positions {
    /// Indexed by ID, for compact IDs (the usual case), where it's faster than a hash map
    Table(Vec<u32>),
    Map(FxHashMap<u64, u32>),
}

impl Positions {
    /// The graph's node IDs, ascending, and their positions
    pub fn of_nodes(graph: &Graph) -> (Vec<u64>, Self) {
        let mut ids = graph.get_node_ids();
        ids.sort_unstable();
        let positions = Self::of(&ids);
        (ids, positions)
    }

    /// The position of each of `ids` (distinct, in any order) in it
    pub fn of(ids: &[u64]) -> Self {
        let n = ids.len();
        let top = ids.iter().max().map_or(0, |&id| id as usize);
        if top <= 2 * n + 64 {
            let mut table = vec![u32::MAX; top + 1];
            for (i, &id) in ids.iter().enumerate() {
                table[id as usize] = i as u32;
            }
            Positions::Table(table)
        } else {
            Positions::Map(
                ids.iter()
                    .enumerate()
                    .map(|(i, &id)| (id, i as u32))
                    .collect(),
            )
        }
    }

    /// The position of `id`, which must be a node's
    #[inline]
    pub fn get(&self, id: u64) -> u32 {
        match self {
            Positions::Table(table) => table[id as usize],
            Positions::Map(map) => map[&id],
        }
    }
}

/// Nodes numbered 0..n by ascending ID, with the neighbors of node `i` (as numbers) in
/// `targets[offsets[i]..offsets[i + 1]]`, ascending
pub(crate) struct Csr {
    pub ids: Vec<u64>,
    pub positions: Positions,
    pub offsets: Vec<usize>,
    pub targets: Vec<u32>,
}

impl Csr {
    /// Each node's successors (its neighbors, when undirected), with parallel edges counted
    /// once and self-loops dropped
    pub fn successors(graph: &Graph) -> Self {
        Self::build(graph, false)
    }

    /// As `successors()`, but a node with a self-loop is one of its own successors
    pub fn successors_with_loops(graph: &Graph) -> Self {
        Self::build(graph, true)
    }

    /// Each node's neighbors with directions ignored (its successors and predecessors, when
    /// directed), with parallel edges counted once and self-loops dropped
    pub fn ignoring_direction(graph: &Graph) -> Self {
        let out = Self::successors(graph);
        if !graph.is_directed() {
            return out;
        }
        let n = out.len();
        let mut offsets = vec![0usize; n + 1];
        for i in 0..n {
            offsets[i + 1] += out.neighbors(i).len();
            for &j in out.neighbors(i) {
                offsets[j as usize + 1] += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets[..n].to_vec();
        let mut targets = vec![0u32; offsets[n]];
        for i in 0..n {
            for &j in out.neighbors(i) {
                targets[fill[i]] = j;
                fill[i] += 1;
                targets[fill[j as usize]] = i as u32;
                fill[j as usize] += 1;
            }
        }
        // A pair linked both ways is listed twice
        let mut write = 0;
        for i in 0..n {
            let (start, end) = (offsets[i], offsets[i + 1]);
            targets[start..end].sort_unstable();
            offsets[i] = write;
            for k in start..end {
                if write == offsets[i] || targets[write - 1] != targets[k] {
                    targets[write] = targets[k];
                    write += 1;
                }
            }
        }
        offsets[n] = write;
        targets.truncate(write);
        Csr {
            ids: out.ids,
            positions: out.positions,
            offsets,
            targets,
        }
    }

    /// Each node's predecessors (its neighbors, when undirected), with parallel edges counted
    /// once and self-loops dropped
    pub fn predecessors(graph: &Graph) -> Self {
        let out = Self::successors(graph);
        if !graph.is_directed() {
            return out;
        }
        let n = out.len();
        let mut offsets = vec![0usize; n + 1];
        for &j in &out.targets {
            offsets[j as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        // Filling in from the sources in order keeps each list ascending
        let mut fill = offsets[..n].to_vec();
        let mut targets = vec![0u32; offsets[n]];
        for i in 0..n {
            for &j in out.neighbors(i) {
                targets[fill[j as usize]] = i as u32;
                fill[j as usize] += 1;
            }
        }
        Csr {
            ids: out.ids,
            positions: out.positions,
            offsets,
            targets,
        }
    }

    fn build(graph: &Graph, loops: bool) -> Self {
        let (ids, positions) = Positions::of_nodes(graph);
        let n = ids.len();
        let position = |id: u64| positions.get(id);
        let adjacency = graph.get_adjacency_list();
        // Each run of nodes' lists, sorted with repeats (parallel edges) and (unless `loops`)
        // the node itself dropped, with their lengths
        let runs: Vec<(Vec<usize>, Vec<u32>)> = ids
            .par_chunks(RUN)
            .enumerate()
            .map(|(r, run)| {
                let mut lengths = Vec::with_capacity(run.len());
                let mut targets = Vec::new();
                let mut row = Vec::new();
                for (k, id) in run.iter().enumerate() {
                    let i = (r * RUN + k) as u32;
                    row.clear();
                    if let Some(neighbors) = adjacency.get(id) {
                        row.extend(
                            neighbors
                                .iter()
                                .map(|&nb| position(nb))
                                .filter(|&j| loops || j != i),
                        );
                    }
                    row.sort_unstable();
                    row.dedup();
                    lengths.push(row.len());
                    targets.extend_from_slice(&row);
                }
                (lengths, targets)
            })
            .collect();
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut targets = Vec::with_capacity(runs.iter().map(|run| run.1.len()).sum());
        for (lengths, run) in runs {
            for length in lengths {
                offsets.push(offsets.last().unwrap() + length);
            }
            targets.extend_from_slice(&run);
        }
        Csr {
            ids,
            positions,
            offsets,
            targets,
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn neighbors(&self, i: usize) -> &[u32] {
        &self.targets[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// What a breadth-first search from one node finds
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reach {
    /// The nodes reached, the source included
    pub reached: usize,
    /// The sum of the distances to them
    pub total: u64,
    /// The largest of those distances
    pub eccentricity: usize,
}

/// A breadth-first search from every node, in parallel, in the order of `csr.ids`
pub(crate) fn reach_from_all(csr: &Csr) -> Vec<Reach> {
    let all: Vec<usize> = (0..csr.len()).collect();
    reach_from(csr, &all)
}

/// A breadth-first search from each of `sources` (node numbers), in parallel, in their order
pub(crate) fn reach_from(csr: &Csr, sources: &[usize]) -> Vec<Reach> {
    let n = csr.len();
    sources
        .par_iter()
        .map_init(
            || (vec![u32::MAX; n], Vec::with_capacity(n)),
            |(dist, queue): &mut (Vec<u32>, Vec<u32>), &source| {
                queue.clear();
                queue.push(source as u32);
                dist[source] = 0;
                let mut head = 0;
                let mut total = 0u64;
                while head < queue.len() {
                    let u = queue[head] as usize;
                    head += 1;
                    let next = dist[u] + 1;
                    for &v in csr.neighbors(u) {
                        if dist[v as usize] == u32::MAX {
                            dist[v as usize] = next;
                            total += next as u64;
                            queue.push(v);
                        }
                    }
                }
                let eccentricity = dist[*queue.last().unwrap() as usize] as usize;
                for &v in queue.iter() {
                    dist[v as usize] = u32::MAX;
                }
                Reach {
                    reached: queue.len(),
                    total,
                    eccentricity,
                }
            },
        )
        .collect()
}

/// A breadth-first search from every node, in parallel, in the order of `csr.ids`, each
/// summed up by `summarize(levels)`, where `levels[d]` counts the nodes at distance `d` (the
/// source alone at distance 0)
pub(crate) fn levels_from_all<T: Send>(
    csr: &Csr,
    summarize: impl Fn(&[usize]) -> T + Sync,
) -> Vec<T> {
    let n = csr.len();
    (0..n)
        .into_par_iter()
        .map_init(
            || (vec![u32::MAX; n], Vec::with_capacity(n), Vec::new()),
            |(dist, queue, levels): &mut (Vec<u32>, Vec<u32>, Vec<usize>), source| {
                queue.clear();
                queue.push(source as u32);
                dist[source] = 0;
                levels.clear();
                // The queue holds the nodes by distance; the current level starts at `first`
                let (mut head, mut first, mut level) = (0, 0, 0);
                while head < queue.len() {
                    let u = queue[head] as usize;
                    if dist[u] != level {
                        levels.push(head - first);
                        (first, level) = (head, dist[u]);
                    }
                    head += 1;
                    let next = level + 1;
                    for &v in csr.neighbors(u) {
                        if dist[v as usize] == u32::MAX {
                            dist[v as usize] = next;
                            queue.push(v);
                        }
                    }
                }
                levels.push(queue.len() - first);
                for &v in queue.iter() {
                    dist[v as usize] = u32::MAX;
                }
                summarize(levels)
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Edge, Node};

    fn graph(directed: bool, edges: &[(u64, u64)]) -> Graph {
        let mut g = Graph::new_rust(directed, false);
        for &(s, t) in edges {
            for id in [s, t] {
                if !g.has_node_id(id) {
                    let label = Some(id.to_string());
                    g.add_node_rust(Node {
                        id,
                        label,
                        attributes: None,
                        types: 0,
                        time: None,
                    })
                    .unwrap();
                }
            }
            g.add_edge_rust(Edge {
                id: 0,
                source: s,
                target: t,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            })
            .unwrap();
        }
        g
    }

    #[test]
    fn test_successors_collapse_parallel_edges_and_drop_loops() {
        let g = graph(false, &[(3, 1), (1, 3), (1, 1), (1, 2)]);
        let csr = Csr::successors(&g);
        assert_eq!(csr.ids, vec![1, 2, 3]);
        assert_eq!(csr.neighbors(0), &[1, 2]);
        assert_eq!(csr.neighbors(1), &[0]);
        assert_eq!(csr.neighbors(2), &[0]);
        let d = graph(true, &[(1, 2), (1, 2), (2, 3)]);
        let csr = Csr::successors(&d);
        assert_eq!(csr.neighbors(0), &[1]);
        assert_eq!(csr.neighbors(1), &[2]);
        assert!(csr.neighbors(2).is_empty());
    }

    #[test]
    fn test_reach_on_a_path_and_a_directed_path() {
        let path = graph(false, &[(1, 2), (2, 3), (3, 4)]);
        let reach = reach_from_all(&Csr::successors(&path));
        let ends = Reach {
            reached: 4,
            total: 6,
            eccentricity: 3,
        };
        assert_eq!(reach[0], ends);
        assert_eq!(reach[1].total, 4);
        assert_eq!(reach[1].eccentricity, 2);
        let directed = graph(true, &[(1, 2), (2, 3)]);
        let reach = reach_from_all(&Csr::successors(&directed));
        assert_eq!(
            reach.iter().map(|r| r.reached).collect::<Vec<_>>(),
            vec![3, 2, 1]
        );
        assert_eq!(reach[2].eccentricity, 0);
    }

    #[test]
    fn test_predecessors_reverse_the_arcs() {
        let d = graph(true, &[(3, 1), (2, 1), (1, 2), (1, 1), (3, 2)]);
        let csr = Csr::predecessors(&d);
        assert_eq!(csr.neighbors(0), &[1, 2]);
        assert_eq!(csr.neighbors(1), &[0, 2]);
        assert!(csr.neighbors(2).is_empty());
        let u = graph(false, &[(1, 2), (2, 3)]);
        assert_eq!(Csr::predecessors(&u).targets, Csr::successors(&u).targets);
    }

    #[test]
    fn test_levels_count_the_nodes_at_each_distance() {
        let star = graph(false, &[(1, 2), (1, 3), (1, 4), (4, 5)]);
        let levels = levels_from_all(&Csr::successors(&star), |l| l.to_vec());
        assert_eq!(levels[0], vec![1, 3, 1]);
        assert_eq!(levels[4], vec![1, 1, 1, 2]);
        let directed = graph(true, &[(1, 2), (2, 3)]);
        let levels = levels_from_all(&Csr::successors(&directed), |l| l.len());
        assert_eq!(levels, vec![3, 2, 1]);
    }
}
