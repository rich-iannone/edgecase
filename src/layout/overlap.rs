// Pushing drawn nodes apart until no two circles overlap
use pyo3::prelude::*;
use rustc_hash::FxHashMap;
use std::f64::consts::PI;

/// The nodes in each cell of a grid, in node order: cell `key` holds
/// `nodes[range.0..range.1]` for `cells[key] == range`
struct Cells<const D: usize> {
    cells: FxHashMap<[i64; D], (usize, usize)>,
    nodes: Vec<usize>,
}

/// A node's cell. This truncates toward zero rather than flooring, so the cells either side of
/// each axis are twice as wide
fn cell_of<const D: usize>(p: &[f64; D], cell: f64) -> [i64; D] {
    p.map(|x| (x / cell) as i64)
}

impl<const D: usize> Cells<D> {
    fn new(pos: &[[f64; D]], cell: f64) -> Self {
        let keys: Vec<[i64; D]> = pos.iter().map(|p| cell_of(p, cell)).collect();
        let mut nodes: Vec<usize> = (0..pos.len()).collect();
        // Stable, so each cell keeps its nodes in node order
        nodes.sort_by_key(|&i| keys[i]);
        let mut cells = FxHashMap::default();
        let mut start = 0;
        for end in 1..=nodes.len() {
            if end == nodes.len() || keys[nodes[end]] != keys[nodes[start]] {
                cells.insert(keys[nodes[start]], (start, end));
                start = end;
            }
        }
        Cells { cells, nodes }
    }

    fn get(&self, key: [i64; D]) -> &[usize] {
        match self.cells.get(&key) {
            Some(&(start, end)) => &self.nodes[start..end],
            None => &[],
        }
    }
}

/// Push overlapping nodes apart until no circles overlap
///
/// Each pass visits the nodes in order and pushes each overlapping pair apart along the line
/// between their centers, by a little more than half the overlap each, moving them as it goes.
/// It stops after a pass that moves nothing, or after `max_passes`.
///
/// # Arguments
/// * `xs`, `ys` - Node centers, by node index
/// * `radii` - Node radii, by node index
/// * `order` - A rank for each node: a pair is pushed apart when the node of lower rank is
///   visited
/// * `rng` - An object with a `uniform(a, b)` method (such as `random.Random`), which picks the
///   direction to push two nodes at the same point
/// * `padding` - Space to leave between circles
/// * `max_passes` - The most passes to make
///
/// # Returns
/// The new `(xs, ys)`
#[pyfunction]
#[pyo3(signature = (xs, ys, radii, order, rng, padding=2.0, max_passes=50))]
pub fn remove_overlaps(
    mut xs: Vec<f64>,
    mut ys: Vec<f64>,
    radii: Vec<f64>,
    order: Vec<usize>,
    rng: &Bound<'_, PyAny>,
    padding: f64,
    max_passes: usize,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let n = xs.len();
    if ys.len() != n || radii.len() != n || order.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "xs, ys, radii and order must have the same length",
        ));
    }
    if xs.iter().chain(&ys).any(|v| !v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "node positions must be finite",
        ));
    }
    if n < 2 {
        return Ok((xs, ys));
    }
    let max_r = radii.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cell = ((max_r + padding) * 2.2).max(1.0);
    let mut way = || {
        let angle = rng
            .call_method1("uniform", (0.0, 2.0 * PI))?
            .extract::<f64>()?;
        Ok::<_, PyErr>([angle.cos(), angle.sin()])
    };
    let mut pos: Vec<[f64; 2]> = xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect();
    push_apart(
        &mut pos, &radii, &order, padding, max_passes, cell, &mut way,
    )?;
    for (i, p) in pos.iter().enumerate() {
        (xs[i], ys[i]) = (p[0], p[1]);
    }
    Ok((xs, ys))
}

/// `remove_overlaps()` in place, in `D` dimensions, with a grid of cells `cell` wide (wider than
/// any pair's least distance, so that overlapping nodes are in neighboring cells), and `way()`
/// the direction (of length 1) to push two nodes at the same point
pub(crate) fn push_apart<const D: usize, E>(
    pos: &mut [[f64; D]],
    radii: &[f64],
    order: &[usize],
    padding: f64,
    max_passes: usize,
    cell: f64,
    way: &mut impl FnMut() -> Result<[f64; D], E>,
) -> Result<(), E> {
    let n = pos.len();
    // The cells about a cell (itself among them), the first axis slowest
    let around = 3usize.pow(D as u32);
    for _ in 0..max_passes {
        let mut moved = false;
        // Where the nodes were at the start of the pass
        let cells = Cells::new(pos, cell);

        for i in 0..n {
            let at = cell_of(&pos[i], cell);
            for t in 0..around {
                let mut key = at;
                let mut rest = t;
                for d in (0..D).rev() {
                    key[d] += (rest % 3) as i64 - 1;
                    rest /= 3;
                }
                for &j in cells.get(key) {
                    if order[j] <= order[i] {
                        continue;
                    }
                    let mut delta = [0.0; D];
                    let mut dist = 0.0;
                    for d in 0..D {
                        delta[d] = pos[i][d] - pos[j][d];
                        dist += delta[d] * delta[d];
                    }
                    let mut dist = f64::sqrt(dist);
                    let min_dist = radii[i] + radii[j] + padding;
                    if dist >= min_dist {
                        continue;
                    }
                    let u = if dist < 0.01 {
                        dist = 0.01;
                        way()?
                    } else {
                        delta.map(|x| x / dist)
                    };
                    let push = (min_dist - dist) * 0.55;
                    for d in 0..D {
                        pos[i][d] += u[d] * push;
                        pos[j][d] -= u[d] * push;
                    }
                    moved = true;
                }
            }
        }

        if !moved {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cells_hold_their_nodes_in_order() {
        let pos = [
            [5.0, 5.0],
            [-5.0, 5.0],
            [25.0, 5.0],
            [6.0, 9.0],
            [-0.5, 0.5],
        ];
        let cells = Cells::new(&pos, 10.0);
        // -5 and -0.5 truncate to cell 0 along with 5 and 6
        assert_eq!(cells.get([0, 0]), &[0, 1, 3, 4]);
        assert_eq!(cells.get([2, 0]), &[2]);
        assert!(cells.get([1, 0]).is_empty());
    }

    #[test]
    fn test_push_apart_in_3d() {
        // Two nodes apart only in z, and two at the same point
        let mut pos = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [9.0, 9.0, 9.0],
            [9.0, 9.0, 9.0],
        ];
        let radii = [1.0; 4];
        let mut way = || Ok::<_, ()>([0.0, 0.0, 1.0]);
        push_apart(&mut pos, &radii, &[0, 1, 2, 3], 0.0, 50, 4.4, &mut way).unwrap();
        let apart =
            |a: [f64; 3], b: [f64; 3]| (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt();
        assert!(apart(pos[0], pos[1]) >= 2.0 - 1e-9);
        assert!(apart(pos[2], pos[3]) >= 2.0 - 1e-9);
        // Pushed along z alone
        for p in &pos {
            assert_eq!(
                (p[0], p[1]),
                if p[0] == 0.0 { (0.0, 0.0) } else { (9.0, 9.0) }
            );
        }
        assert!(pos[0][2] < 0.0 && pos[1][2] > 1.0);
    }
}
