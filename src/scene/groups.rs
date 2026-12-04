// The groups of nodes that the viewer draws as one stand-in each where they are small on screen
// (W16): a tree of them over a graph laid out whole. At its top are the plot's clusters where it
// has them (the payload's "cluster" column), in their order, and then the nodes in none; in each
// of those, the cells of an octree over the nodes' positions (a quadtree in 2D), split until a
// cell holds at most `GROUP_LEAF` nodes. A node that would be alone in its cell is in the cell
// above it, as are the nodes of a cell that can't be split (all at one point), and a cell whose
// nodes would all be in one of its parts is that part, so that no group has the same nodes as
// one inside it.
//
// The viewer draws the largest groups that are small enough on screen, so a tree rather than
// one level of groups: on the country of 100,000 nodes in 3D, at the fit, its clusters of about
// 340 nodes leave three quarters of the nodes drawn, and the tree 3%.
//
// The groups are in preorder, each one's parent before it and its descendants right after it,
// and each node is in the smallest group that holds it, or in none (alone in its cluster, or
// alone in none). Each group's count, middle, spread and mean colors are worked out from the
// nodes (`stats()`, `mean_colors()`), here as in the viewer, which works them out again as its
// simulation moves the nodes and its controls color them.

/// The most nodes of a group that isn't split
pub const GROUP_LEAF: usize = 16;

pub struct Groups {
    /// Each group's parent plus 1, or 0 for a root
    pub parent: Vec<u32>,
    /// Each node's group plus 1, or 0 for none
    pub of: Vec<u32>,
    /// Each root's cluster, in their order: its place among the clusters plus 1, or 0 for the
    /// nodes in none
    pub roots: Vec<u32>,
}

/// Each group's number of nodes, their middle, and their spread, the root of their mean squared
/// distance from it
pub struct Stats {
    pub count: Vec<u32>,
    pub middle: Vec<[f64; 3]>,
    pub spread: Vec<f64>,
}

/// The groups of the nodes at `at` (`z` 0 in 2D) in `dim` dimensions, under the clusters of
/// `cluster` (each node's, from 1, 0 for none) if there are any
pub fn groups(at: &[[f64; 3]], dim: usize, cluster: Option<&[u32]>) -> Groups {
    let n = at.len();
    let mut sets: Vec<(u32, Vec<usize>)> = match cluster {
        Some(of) => {
            let most = of.iter().copied().max().unwrap_or(0) as usize;
            let mut sets: Vec<(u32, Vec<usize>)> =
                (0..=most).map(|c| (c as u32, Vec::new())).collect();
            for (k, &c) in of.iter().enumerate() {
                sets[c as usize].1.push(k);
            }
            // The nodes in no cluster after the clusters
            sets.rotate_left(1);
            sets
        }
        None => vec![(0, (0..n).collect())],
    };
    let mut out = Groups {
        parent: Vec::new(),
        of: vec![0; n],
        roots: Vec::new(),
    };
    for (c, members) in sets.iter_mut() {
        if members.len() < 2 {
            continue;
        }
        out.roots.push(*c);
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &k in members.iter() {
            for a in 0..dim {
                lo[a] = lo[a].min(at[k][a]);
                hi[a] = hi[a].max(at[k][a]);
            }
        }
        out.cells(at, dim, std::mem::take(members), lo, hi);
    }
    out
}

impl Groups {
    /// The cells of the octree over `members`, in the box from `lo` to `hi`, in preorder
    fn cells(
        &mut self,
        at: &[[f64; 3]],
        dim: usize,
        members: Vec<usize>,
        lo: [f64; 3],
        hi: [f64; 3],
    ) {
        let parts = 1 << dim;
        let mut stack = vec![(members, lo, hi, 0u32)];
        while let Some((members, mut lo, mut hi, parent)) = stack.pop() {
            let g = self.parent.len() as u32 + 1;
            self.parent.push(parent);
            for &k in &members {
                self.of[k] = g;
            }
            // Its parts, once its nodes aren't all in one of them; none for a small cell, or one
            // that can't be split
            let mut split = Vec::new();
            while members.len() > GROUP_LEAF {
                let mid: [f64; 3] = std::array::from_fn(|a| (lo[a] + hi[a]) / 2.0);
                if !(0..dim).any(|a| lo[a] < mid[a] && mid[a] < hi[a]) {
                    break;
                }
                let part = |k: usize| {
                    (0..dim)
                        .filter(|&a| at[k][a] >= mid[a])
                        .fold(0, |p, a| p | (1 << a))
                };
                let mut by: Vec<Vec<usize>> = vec![Vec::new(); parts];
                for &k in &members {
                    by[part(k)].push(k);
                }
                let box_of = |p: usize| -> ([f64; 3], [f64; 3]) {
                    let mut b = (lo, hi);
                    for a in 0..dim {
                        if p & (1 << a) != 0 {
                            b.0[a] = mid[a];
                        } else {
                            b.1[a] = mid[a];
                        }
                    }
                    b
                };
                if let Some(p) = (0..parts).find(|&p| by[p].len() == members.len()) {
                    (lo, hi) = box_of(p);
                    continue;
                }
                split = by
                    .into_iter()
                    .enumerate()
                    .filter(|(_, part)| part.len() >= 2)
                    .map(|(p, part)| {
                        let (l, h) = box_of(p);
                        (part, l, h, g)
                    })
                    .collect();
                break;
            }
            // In preorder, the first part next
            stack.extend(split.into_iter().rev());
        }
    }

    /// Each group's number of nodes, middle and spread, of the nodes at `at`; of those `shown`
    /// (all of them for None), as the viewer has them, a group with none shown having a count of 0
    pub fn stats(&self, at: &[[f64; 3]], shown: Option<&[bool]>) -> Stats {
        let len = self.parent.len();
        let shown = |k: usize| shown.is_none_or(|s| s[k]);
        let mut count = vec![0u32; len];
        let mut sum = vec![[0.0f64; 3]; len];
        for (k, &g) in self.of.iter().enumerate() {
            if g > 0 && shown(k) {
                count[g as usize - 1] += 1;
                for a in 0..3 {
                    sum[g as usize - 1][a] += at[k][a];
                }
            }
        }
        // A group's descendants are after it, so each one's own sums are whole when it's reached
        for g in (0..len).rev() {
            if let Some(p) = (self.parent[g] as usize).checked_sub(1) {
                count[p] += count[g];
                for a in 0..3 {
                    sum[p][a] += sum[g][a];
                }
            }
        }
        let middle: Vec<[f64; 3]> = (0..len)
            .map(|g| std::array::from_fn(|a| sum[g][a] / count[g] as f64))
            .collect();
        // Each node's squared distance from the middle of each group that holds it
        let mut squares = vec![0.0f64; len];
        for (k, &g) in self.of.iter().enumerate() {
            let mut g = if shown(k) { g as usize } else { 0 };
            while g > 0 {
                let m = middle[g - 1];
                squares[g - 1] += (0..3).map(|a| (at[k][a] - m[a]).powi(2)).sum::<f64>();
                g = self.parent[g - 1] as usize;
            }
        }
        let spread = (0..len)
            .map(|g| (squares[g] / count[g] as f64).sqrt())
            .collect();
        Stats {
            count,
            middle,
            spread,
        }
    }

    /// Each group's mean of the nodes' `colors`, as they are given (OKLab, and an alpha), over
    /// `count` (as `stats()` counts them, of those `shown`)
    pub fn mean_colors(
        &self,
        colors: &[[f64; 4]],
        count: &[u32],
        shown: Option<&[bool]>,
    ) -> Vec<[f64; 4]> {
        let len = self.parent.len();
        let mut sum = vec![[0.0f64; 4]; len];
        for (k, &g) in self.of.iter().enumerate() {
            if g > 0 && shown.is_none_or(|s| s[k]) {
                for c in 0..4 {
                    sum[g as usize - 1][c] += colors[k][c];
                }
            }
        }
        for g in (0..len).rev() {
            if let Some(p) = (self.parent[g] as usize).checked_sub(1) {
                for c in 0..4 {
                    sum[p][c] += sum[g][c];
                }
            }
        }
        (0..len)
            .map(|g| std::array::from_fn(|c| sum[g][c] / count[g] as f64))
            .collect()
    }

    /// Each group's mean of `value(k)` over its nodes `shown`, over `count` (as `stats()` counts
    /// them)
    pub fn mean(
        &self,
        value: impl Fn(usize) -> f64,
        count: &[u32],
        shown: Option<&[bool]>,
    ) -> Vec<f64> {
        let len = self.parent.len();
        let mut sum = vec![0.0f64; len];
        for (k, &g) in self.of.iter().enumerate() {
            if g > 0 && shown.is_none_or(|s| s[k]) {
                sum[g as usize - 1] += value(k);
            }
        }
        for g in (0..len).rev() {
            if let Some(p) = (self.parent[g] as usize).checked_sub(1) {
                sum[p] += sum[g];
            }
        }
        (0..len).map(|g| sum[g] / count[g] as f64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The groups in the tree, each one's nodes, by its parents and `of`
    fn members(g: &Groups) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); g.parent.len()];
        for (k, &first) in g.of.iter().enumerate() {
            let mut at = first as usize;
            while at > 0 {
                out[at - 1].push(k);
                at = g.parent[at - 1] as usize;
            }
        }
        out
    }

    fn grid(n: usize) -> Vec<[f64; 3]> {
        (0..n)
            .map(|k| [(k % 10) as f64, ((k / 10) % 10) as f64, (k / 100) as f64])
            .collect()
    }

    #[test]
    fn the_tree_is_in_preorder_and_splits_down_to_the_leaf_size() {
        let at = grid(1000);
        let g = groups(&at, 3, None);
        let of = members(&g);
        assert_eq!(g.roots, vec![0]);
        assert_eq!(of[0].len(), 1000);
        for (k, &p) in g.parent.iter().enumerate().skip(1) {
            // A parent before its child, and the groups between them its descendants
            let p = p as usize - 1;
            assert!(p < k && of[p].len() > of[k].len());
            assert!((p + 1..k).all(|j| of[j].iter().all(|v| of[p].contains(v))));
        }
        for (k, &first) in g.of.iter().enumerate() {
            // Each node in the smallest group that holds it: no child of its group holds it
            let at = first as usize - 1;
            assert!(!g
                .parent
                .iter()
                .enumerate()
                .any(|(c, &p)| p as usize == at + 1 && of[c].contains(&k)));
        }
        // A group past the leaf size is split; none is split into one part
        for (k, nodes) in of.iter().enumerate() {
            let parts = g.parent.iter().filter(|&&p| p as usize == k + 1).count();
            assert!(parts != 1 || nodes.len() > of[k + 1].len());
            if parts == 0 {
                assert!(nodes.len() <= GROUP_LEAF);
            }
        }
    }

    #[test]
    fn clusters_are_the_roots_and_a_node_alone_is_in_none() {
        let at = grid(60);
        // Three clusters, of 30 nodes, one node and 19, and ten nodes in none
        let cluster: Vec<u32> = (0..60)
            .map(|k| match k {
                0..30 => 1,
                30 => 2,
                31..50 => 3,
                _ => 0,
            })
            .collect();
        let g = groups(&at, 3, Some(&cluster));
        assert_eq!(g.roots, vec![1, 3, 0]);
        assert_eq!(g.of[30], 0);
        let of = members(&g);
        let roots: Vec<&Vec<usize>> = g
            .parent
            .iter()
            .enumerate()
            .filter(|(_, &p)| p == 0)
            .map(|(k, _)| &of[k])
            .collect();
        assert_eq!(roots[0], &(0..30).collect::<Vec<_>>());
        assert_eq!(roots[1], &(31..50).collect::<Vec<_>>());
        assert_eq!(roots[2], &(50..60).collect::<Vec<_>>());
    }

    #[test]
    fn nodes_at_one_point_are_one_group() {
        let at = vec![[1.0, 2.0, 0.0]; 40];
        let g = groups(&at, 2, None);
        assert_eq!(g.parent, vec![0]);
        assert!(g.of.iter().all(|&v| v == 1));
        let s = g.stats(&at, None);
        assert_eq!(
            (s.count[0], s.middle[0], s.spread[0]),
            (40, [1.0, 2.0, 0.0], 0.0)
        );
    }

    #[test]
    fn the_stats_are_of_each_groups_nodes() {
        let at = grid(500);
        let g = groups(&at, 3, None);
        let s = g.stats(&at, None);
        let colors: Vec<[f64; 4]> = (0..500).map(|k| [k as f64, 0.0, 1.0, 0.5]).collect();
        let mean = g.mean_colors(&colors, &s.count, None);
        for (k, nodes) in members(&g).iter().enumerate() {
            let c = nodes.len() as f64;
            let m: [f64; 3] =
                std::array::from_fn(|a| nodes.iter().map(|&v| at[v][a]).sum::<f64>() / c);
            let sq = nodes
                .iter()
                .map(|&v| (0..3).map(|a| (at[v][a] - m[a]).powi(2)).sum::<f64>())
                .sum::<f64>();
            assert_eq!(s.count[k] as usize, nodes.len());
            assert!((0..3).all(|a| (s.middle[k][a] - m[a]).abs() < 1e-9));
            assert!((s.spread[k] - (sq / c).sqrt()).abs() < 1e-9);
            let l = nodes.iter().map(|&v| v as f64).sum::<f64>() / c;
            assert!((mean[k][0] - l).abs() < 1e-9 && mean[k][3] == 0.5);
        }
    }

    #[test]
    fn the_stats_are_of_the_nodes_shown() {
        let at = grid(500);
        let g = groups(&at, 3, None);
        // The nodes of odd x hidden, and with them every node of some groups
        let shown: Vec<bool> = (0..500).map(|k| k % 2 == 0).collect();
        let s = g.stats(&at, Some(&shown));
        let colors: Vec<[f64; 4]> = (0..500).map(|k| [k as f64, 0.0, 1.0, 0.5]).collect();
        let mean = g.mean_colors(&colors, &s.count, Some(&shown));
        let size = g.mean(|k| k as f64, &s.count, Some(&shown));
        for (k, nodes) in members(&g).iter().enumerate() {
            let nodes: Vec<usize> = nodes.iter().copied().filter(|&v| shown[v]).collect();
            assert_eq!(s.count[k] as usize, nodes.len());
            if nodes.is_empty() {
                continue;
            }
            let c = nodes.len() as f64;
            let m: [f64; 3] =
                std::array::from_fn(|a| nodes.iter().map(|&v| at[v][a]).sum::<f64>() / c);
            let sq = nodes
                .iter()
                .map(|&v| (0..3).map(|a| (at[v][a] - m[a]).powi(2)).sum::<f64>())
                .sum::<f64>();
            assert!((0..3).all(|a| (s.middle[k][a] - m[a]).abs() < 1e-9));
            assert!((s.spread[k] - (sq / c).sqrt()).abs() < 1e-9);
            let l = nodes.iter().map(|&v| v as f64).sum::<f64>() / c;
            assert!((mean[k][0] - l).abs() < 1e-9 && (size[k] - l).abs() < 1e-9);
        }
    }
}
