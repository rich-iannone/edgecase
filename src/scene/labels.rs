// Which node labels a plot draws: up to a limit, in order of priority (highlighted nodes, then
// larger ones, then those of higher degree), leaving out any that would overlap one drawn before
// it, so that the labels of a large graph can be read. In 3D, a label that a nearer node covers is
// left out too. The viewer chooses again, by the same rule, for what is in view (see
// `labelLayer()` in `static/viewer.js`)
use rustc_hash::FxHashMap;

/// With no more nodes than this, a plot draws every label, and otherwise `AUTO_MAX` of them
pub const ALL_MAX: usize = 50;
pub const AUTO_MAX: usize = 30;
/// A character's width, as a share of the font size: about that of the plot's fonts
pub const CHAR_W: f64 = 0.58;
/// The room left between labels
const GAP: f64 = 2.0;

/// How many labels a plot of `n` nodes draws when `max_labels=` doesn't say: None for all
pub fn auto_limit(n: usize) -> Option<usize> {
    (n > ALL_MAX).then_some(AUTO_MAX)
}

/// The nodes in order of priority: by highlight level (`level`, accent first), then radius,
/// then degree, and then in their own order
pub fn priority(level: Option<&[u8]>, r: &[f64], degree: &[usize]) -> Vec<usize> {
    let lv = |k: usize| level.map_or(0, |l| l[k]);
    let mut order: Vec<usize> = (0..r.len()).collect();
    order.sort_by(|&a, &b| {
        lv(b)
            .cmp(&lv(a))
            .then(r[b].total_cmp(&r[a]))
            .then(degree[b].cmp(&degree[a]))
            .then(a.cmp(&b))
    });
    order
}

/// The box (left, top, right, bottom) of a label of `chars` characters in `font`, centered under
/// a node at `x`, `y` of radius `r`, as `draw_labels()` draws it
fn label_box(chars: usize, x: f64, y: f64, r: f64, font: f64) -> [f64; 4] {
    let half = chars as f64 * font * CHAR_W / 2.0;
    let top = y + r + 2.0;
    [x - half, top, x + half, top + font * 1.25]
}

/// The nodes drawn in a 3D scene, by the cells of a grid, for the labels that nearer ones cover.
/// The nodes are drawn by depth, far to near, and the labels over them all, so a label under a
/// node that is drawn after its own would be drawn over that nearer node
pub struct Cover<'a> {
    x: &'a [f64],
    y: &'a [f64],
    r: &'a [f64],
    depth: &'a [f64],
    cell: f64,
    grid: FxHashMap<(i64, i64), Vec<usize>>,
}

impl<'a> Cover<'a> {
    /// The nodes at `x`, `y` of radii `r` and depths `depth` (toward the eye) for which `drawn`
    /// holds, as they might cover the labels of `texts` in `font`
    pub fn new(
        texts: &[String],
        x: &'a [f64],
        y: &'a [f64],
        r: &'a [f64],
        depth: &'a [f64],
        font: f64,
        drawn: impl Fn(usize) -> bool,
    ) -> Self {
        let cell = (font * 8.0).max(1.0);
        // Only the cells that a label is in, so that a node near the eye, drawn large, takes no
        // more of them than the labels do
        let (mut lo, mut hi) = ((i64::MAX, i64::MAX), (i64::MIN, i64::MIN));
        for (k, text) in texts.iter().enumerate() {
            let chars = text.chars().count();
            if chars > 0 {
                let b = label_box(chars, x[k], y[k], r[k], font);
                let ((c0, r0), (c1, r1)) = cells(&b, cell);
                (lo, hi) = ((lo.0.min(c0), lo.1.min(r0)), (hi.0.max(c1), hi.1.max(r1)));
            }
        }
        let mut grid: FxHashMap<(i64, i64), Vec<usize>> = FxHashMap::default();
        for k in (0..x.len()).filter(|&k| drawn(k)) {
            let disc = [x[k] - r[k], y[k] - r[k], x[k] + r[k], y[k] + r[k]];
            let ((c0, r0), (c1, r1)) = cells(&disc, cell);
            for c in c0.max(lo.0)..=c1.min(hi.0) {
                for row in r0.max(lo.1)..=r1.min(hi.1) {
                    grid.entry((c, row)).or_default().push(k);
                }
            }
        }
        Cover {
            x,
            y,
            r,
            depth,
            cell,
            grid,
        }
    }

    /// Whether a node drawn after node `k` (nearer, or as near and after it in order) covers
    /// some of the box `b` of its label
    fn covers(&self, k: usize, b: &[f64; 4]) -> bool {
        let nearer = |j: usize| (self.depth[j], j) > (self.depth[k], k);
        let over = |j: usize| {
            let dx = (b[0] - self.x[j]).max(0.0).max(self.x[j] - b[2]);
            let dy = (b[1] - self.y[j]).max(0.0).max(self.y[j] - b[3]);
            dx * dx + dy * dy < self.r[j] * self.r[j]
        };
        let ((c0, r0), (c1, r1)) = cells(b, self.cell);
        (c0..=c1).any(|c| {
            (r0..=r1).any(|row| {
                self.grid
                    .get(&(c, row))
                    .is_some_and(|nodes| nodes.iter().any(|&j| nearer(j) && over(j)))
            })
        })
    }
}

/// The first and last cells, (column, row), of a grid of `cell` that the box `b` covers
fn cells(b: &[f64; 4], cell: f64) -> ((i64, i64), (i64, i64)) {
    let at = |v: f64| (v / cell).floor() as i64;
    ((at(b[0]), at(b[1])), (at(b[2]), at(b[3])))
}

/// Which labels are drawn: all of them when `limit` is None, and otherwise up to `limit` of
/// them, taken in `order`, each one that doesn't overlap one taken before it. An empty label
/// isn't counted. With `cover`, in 3D, none that a nearer node covers is drawn
#[allow(clippy::too_many_arguments)]
pub fn choose(
    texts: &[String],
    x: &[f64],
    y: &[f64],
    r: &[f64],
    font: f64,
    order: &[usize],
    limit: Option<usize>,
    cover: Option<&Cover<'_>>,
) -> Vec<bool> {
    let covered = |k: usize, chars: usize| {
        cover.is_some_and(|c| c.covers(k, &label_box(chars, x[k], y[k], r[k], font)))
    };
    let Some(limit) = limit else {
        return (0..texts.len())
            .map(|k| !covered(k, texts[k].chars().count()))
            .collect();
    };
    let mut shown = vec![false; texts.len()];
    // The boxes taken, by the cells of a grid that they cover
    let cell = (font * 8.0).max(1.0);
    let mut grid: FxHashMap<(i64, i64), Vec<[f64; 4]>> = FxHashMap::default();
    let mut count = 0;
    for &k in order {
        if count == limit {
            break;
        }
        let chars = texts[k].chars().count();
        if chars == 0 {
            continue;
        }
        let b = label_box(chars, x[k], y[k], r[k], font);
        let cells = |b: &[f64; 4]| {
            let ((c0, r0), (c1, r1)) = cells(b, cell);
            (c0..=c1).flat_map(move |c| (r0..=r1).map(move |r| (c, r)))
        };
        let overlaps = |o: &[f64; 4]| {
            b[0] < o[2] + GAP && o[0] < b[2] + GAP && b[1] < o[3] + GAP && o[1] < b[3] + GAP
        };
        if cells(&b).any(|c| grid.get(&c).is_some_and(|boxes| boxes.iter().any(overlaps)))
            || covered(k, chars)
        {
            continue;
        }
        for c in cells(&b) {
            grid.entry(c).or_default().push(b);
        }
        shown[k] = true;
        count += 1;
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_plot_draws_every_label_of_a_small_graph() {
        assert_eq!(auto_limit(50), None);
        assert_eq!(auto_limit(51), Some(AUTO_MAX));
    }

    #[test]
    fn highlighted_larger_and_better_joined_nodes_come_first() {
        let r = [5.0, 5.0, 9.0, 5.0];
        let degree = [1, 3, 0, 3];
        assert_eq!(priority(None, &r, &degree), [2, 1, 3, 0]);
        assert_eq!(priority(Some(&[0, 0, 0, 2]), &r, &degree), [3, 2, 1, 0]);
    }

    #[test]
    fn labels_that_would_overlap_are_left_out() {
        // Nodes 0 and 1 are too close for both labels, and 2 is far from both
        let t = texts(&["alpha", "beta", "gamma", ""]);
        let (x, y, r) = ([0.0, 10.0, 200.0, 400.0], [0.0, 0.0, 0.0, 0.0], [5.0; 4]);
        let order = [3, 1, 0, 2];
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, Some(10), None),
            [false, true, true, false]
        );
        // Up to the limit
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, Some(1), None),
            [false, true, false, false]
        );
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, Some(0), None),
            [false; 4]
        );
        // Without a limit, all of them, however close
        assert_eq!(choose(&t, &x, &y, &r, 10.0, &order, None, None), [true; 4]);
        // One under the other overlaps if they're close enough
        let (x, y) = ([0.0, 0.0, 0.0, 0.0], [0.0, 12.0, 40.0, 80.0]);
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &[0, 1, 2], Some(10), None),
            [true, false, true, false]
        );
    }

    #[test]
    fn in_3d_a_nearer_node_covers_a_label() {
        // Node 1 sits on node 0's label, node 2 on node 3's, and 4 is alone; 1 is nearer than 0,
        // and 2 is farther than 3, so only 0's label is covered
        let t = texts(&["alpha", "beta", "gamma", "delta", "eps"]);
        let x = [0.0, 0.0, 300.0, 300.0, 600.0];
        let y = [0.0, 20.0, 20.0, 0.0, 0.0];
        let (r, depth) = ([5.0; 5], [0.0, 1.0, -1.0, 0.0, 0.0]);
        let order = [0, 1, 2, 3, 4];
        let all = |_: usize| true;
        let cover = Cover::new(&t, &x, &y, &r, &depth, 10.0, all);
        let expect = [false, true, true, true, true];
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, None, Some(&cover)),
            expect
        );
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, Some(9), Some(&cover)),
            expect
        );
        // Up to the limit, the one covered not counted
        let shown = choose(&t, &x, &y, &r, 10.0, &order, Some(2), Some(&cover));
        assert_eq!(shown, [false, true, true, false, false]);
        // A node that isn't drawn covers nothing, and of two at the same depth, the one drawn
        // after the other covers its label
        let cover = Cover::new(&t, &x, &y, &r, &depth, 10.0, |k| k != 1);
        assert_eq!(
            choose(&t, &x, &y, &r, 10.0, &order, None, Some(&cover)),
            [true; 5]
        );
        let level = [0.0; 5];
        let (x, y) = ([0.0, 0.0, 300.0, 300.0, 600.0], [20.0, 0.0, 0.0, 20.0, 0.0]);
        let cover = Cover::new(&t, &x, &y, &r, &level, 10.0, all);
        let shown = choose(&t, &x, &y, &r, 10.0, &order, None, Some(&cover));
        assert_eq!(shown, [true, true, false, true, true]);
        // A node whose disc misses the box's corner leaves it
        let (x, y) = ([0.0, 9.8], [0.0, 23.5]);
        let t = texts(&["ab", "cd"]);
        let cover = Cover::new(&t, &x, &y, &r[..2], &depth[..2], 10.0, all);
        assert_eq!(
            choose(&t, &x, &y, &r[..2], 10.0, &[0, 1], None, Some(&cover)),
            [true; 2]
        );
    }
}
