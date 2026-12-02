// Packing the laid-out pieces of a graph (its components): in rows to fill a frame, or in 3D,
// in a ball
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

/// A running total that comes out as Python's `sum()` of the same floats does: Neumaier's
/// compensated sum from Python 3.12, and a plain one before. The packing turns on comparing
/// such totals with each other, so they have to agree to the last bit
struct PySum {
    total: f64,
    compensation: f64,
    compensated: bool,
}

impl PySum {
    fn new(compensated: bool) -> Self {
        PySum {
            total: 0.0,
            compensation: 0.0,
            compensated,
        }
    }

    fn add(&mut self, x: f64) {
        let t = self.total + x;
        if self.compensated {
            self.compensation += if self.total.abs() >= x.abs() {
                (self.total - t) + x
            } else {
                (x - t) + self.total
            };
        }
        self.total = t;
    }

    fn value(&self) -> f64 {
        if self.compensation != 0.0 && self.compensation.is_finite() {
            self.total + self.compensation
        } else {
            self.total
        }
    }
}

fn py_sum(values: &[f64], compensated: bool) -> f64 {
    let mut sum = PySum::new(compensated);
    for &v in values {
        sum.add(v);
    }
    sum.value()
}

/// Python's `max()`: the first of the greatest
fn py_max(values: &[f64]) -> f64 {
    values[1..]
        .iter()
        .fold(values[0], |m, &v| if v > m { v } else { m })
}

/// How rows of pieces fit a frame: the scale they can be drawn at, or `None` once it's clear
/// they can't be drawn larger than `to_beat`
struct Shelving {
    widths: Vec<f64>,
    heights: Vec<f64>,
    gap: f64,
    frame: (f64, f64),
    compensated: bool,
}

/// A bound on a scale, from totals that can only grow, needs this much slack to hold when the
/// height total is compensated and so isn't exactly monotone
const SLACK: f64 = 1e-6;

impl Shelving {
    /// Shelve the pieces in order into rows no wider than `row_width` (a row always takes one
    /// piece), returning the row lengths and the scale
    fn shelve(&self, row_width: f64, to_beat: f64) -> Option<(Vec<usize>, f64)> {
        let (frame_w, frame_h) = self.frame;
        let gap = self.gap;
        let mut rows = Vec::new();
        let mut total_w = f64::NEG_INFINITY;
        let mut heights = PySum::new(self.compensated);

        // Adds the row `start..end` to the totals, and tells whether the scale might still beat
        // `to_beat`
        let mut close = |start: usize, end: usize, rows: &mut Vec<usize>| {
            let row_w =
                py_sum(&self.widths[start..end], self.compensated) + gap * (end - start - 1) as f64;
            if row_w > total_w {
                total_w = row_w;
            }
            heights.add(py_max(&self.heights[start..end]));
            rows.push(end - start);
            let total_h = heights.value() + gap * (rows.len() - 1) as f64;
            frame_w / total_w.max(1e-9) > to_beat
                && frame_h / total_h.max(1e-9) * (1.0 + SLACK) > to_beat
        };

        let mut start = 0;
        let mut used = 0.0;
        for k in 0..self.widths.len() {
            let w = self.widths[k];
            if k > start && used + gap + w > row_width {
                if !close(start, k, &mut rows) {
                    return None;
                }
                start = k;
                used = 0.0;
            }
            used += (if k > start { gap } else { 0.0 }) + w;
        }
        if !close(start, self.widths.len(), &mut rows) {
            return None;
        }

        let total_h = heights.value() + gap * (rows.len() - 1) as f64;
        let scale = (frame_w / total_w.max(1e-9)).min(frame_h / total_h.max(1e-9));
        Some((rows, scale))
    }
}

/// Shelve pieces in rows to fill a frame, trying each row width that ends a row after some
/// piece and keeping the one that draws the whole largest
///
/// # Arguments
/// * `widths`, `heights` - The pieces' sizes, in the order they're shelved
/// * `gap` - Space between pieces, and between rows
/// * `frame_w`, `frame_h` - The frame to fill
/// * `compensated` - Whether to add as Python 3.12 and later do (see `PySum`), so that the
///   rows are those of the Python version of this
///
/// # Returns
/// The number of pieces in each row, top to bottom
#[pyfunction]
#[pyo3(signature = (widths, heights, gap, frame_w, frame_h, compensated))]
pub fn shelve_pieces(
    widths: Vec<f64>,
    heights: Vec<f64>,
    gap: f64,
    frame_w: f64,
    frame_h: f64,
    compensated: bool,
) -> PyResult<Vec<usize>> {
    if widths.len() != heights.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "widths and heights must have the same length",
        ));
    }
    if widths
        .iter()
        .chain(&heights)
        .any(|v| !(v.is_finite() && *v >= 0.0))
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "piece sizes must be finite and not negative",
        ));
    }
    if widths.is_empty() {
        return Ok(Vec::new());
    }

    // The width of the first k + 1 pieces in a row, for each k
    let mut candidates = Vec::with_capacity(widths.len());
    let mut sum = PySum::new(compensated);
    for (k, &w) in widths.iter().enumerate() {
        sum.add(w);
        candidates.push(sum.value() + gap * k as f64);
    }
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();

    let shelving = Shelving {
        widths,
        heights,
        gap,
        frame: (frame_w, frame_h),
        compensated,
    };
    let mut best: Option<Vec<usize>> = None;
    let mut best_scale = -1.0;
    for (c, &row_width) in candidates.iter().enumerate() {
        let to_beat = best_scale * (1.0 + 1e-9);
        // The first row holds at least the pieces that the narrower width before this one
        // fits (they fall short of this width by a whole piece and gap), so the whole is at
        // least that wide
        if c > 0
            && best.is_some()
            && frame_w / candidates[c - 1].max(1e-9) * (1.0 + SLACK) <= to_beat
        {
            continue;
        }
        if let Some((rows, scale)) = shelving.shelve(row_width, to_beat) {
            if scale > to_beat {
                best = Some(rows);
                best_scale = scale;
            }
        }
    }
    Ok(best.unwrap_or_default())
}

/// The densest that balls pack (Kepler's), so that a ball of the balls placed is no smaller
/// than this many times their volume: where the search for room for the next one starts
const DENSEST: f64 = 0.74;

/// The directions tried for each ball, of which the one with room nearest the middle is kept
const TRIES: usize = 8;

/// Balls placed so far, each kept in a grid of cells as wide as the largest balls of its size
/// class (the radii up to `least` times a power of 2), so that finding one that a new ball would
/// overlap looks at a few cells of each class
struct Balls {
    least: f64,
    centers: Vec<[f64; 3]>,
    radii: Vec<f64>,
    classes: Vec<Class>,
}

struct Class {
    cell: f64,
    largest: f64,
    members: Vec<u32>,
    cells: FxHashMap<[i64; 3], Vec<u32>>,
}

impl Balls {
    fn new(least: f64) -> Self {
        Balls {
            least,
            centers: Vec::new(),
            radii: Vec::new(),
            classes: Vec::new(),
        }
    }

    fn class_of(&self, r: f64) -> usize {
        (r / self.least).log2().ceil().max(0.0) as usize
    }

    fn add(&mut self, at: [f64; 3], r: f64) {
        let k = self.centers.len() as u32;
        self.centers.push(at);
        self.radii.push(r);
        let c = self.class_of(r);
        while self.classes.len() <= c {
            let cell = 2.0 * self.least * 2f64.powi(self.classes.len() as i32);
            self.classes.push(Class {
                cell,
                largest: 0.0,
                members: Vec::new(),
                cells: FxHashMap::default(),
            });
        }
        let class = &mut self.classes[c];
        class.largest = class.largest.max(r);
        class.members.push(k);
        let key = at.map(|v| (v / class.cell).floor() as i64);
        class.cells.entry(key).or_default().push(k);
    }

    /// A placed ball that a ball of radius `r` at `at` would overlap
    fn blocker(&self, at: [f64; 3], r: f64) -> Option<usize> {
        let hits = |k: u32| {
            let c = self.centers[k as usize];
            let reach = r + self.radii[k as usize];
            let d2 = (0..3).map(|i| (at[i] - c[i]).powi(2)).sum::<f64>();
            d2 < reach * reach * (1.0 - 1e-9)
        };
        for class in &self.classes {
            if class.members.is_empty() {
                continue;
            }
            let reach = r + class.largest;
            let lo = at.map(|v| ((v - reach) / class.cell).floor() as i64);
            let hi = at.map(|v| ((v + reach) / class.cell).floor() as i64);
            let cells = (0..3).map(|i| (hi[i] - lo[i] + 1) as f64).product::<f64>();
            if cells > class.members.len() as f64 {
                if let Some(&k) = class.members.iter().find(|&&k| hits(k)) {
                    return Some(k as usize);
                }
                continue;
            }
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        if let Some(found) = class.cells.get(&[x, y, z]) {
                            if let Some(&k) = found.iter().find(|&&k| hits(k)) {
                                return Some(k as usize);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// The nearest distance from `origin`, from `from` out along the direction `u` and short of
    /// `beyond`, at which a ball of radius `r` has room: past each ball in the way in turn
    fn room(&self, origin: [f64; 3], u: [f64; 3], from: f64, beyond: f64, r: f64) -> Option<f64> {
        let mut d = from;
        while d < beyond {
            let Some(k) = self.blocker([0, 1, 2].map(|i| origin[i] + u[i] * d), r) else {
                return Some(d);
            };
            // Where the ray leaves the ball that blocks it, grown by `r`
            let c = [0, 1, 2].map(|i| self.centers[k][i] - origin[i]);
            let reach = r + self.radii[k];
            let along = (0..3).map(|i| u[i] * c[i]).sum::<f64>();
            let off = (0..3).map(|i| c[i] * c[i]).sum::<f64>() - along * along;
            let out = along + (reach * reach - off).max(0.0).sqrt();
            d = out.max(d + 1e-9 * reach) * (1.0 + 1e-12);
        }
        None
    }
}

/// The `t`th of a sequence of directions that spreads evenly over the sphere from any start (the
/// R2 sequence, by area)
fn direction(t: usize) -> [f64; 3] {
    // The plastic number, whose powers step the sequence
    const G: f64 = 1.324_717_957_244_746;
    let u = (0.5 + t as f64 / G).fract();
    let v = (0.5 + t as f64 / (G * G)).fract();
    let z = 2.0 * u - 1.0;
    let ring = (1.0 - z * z).max(0.0).sqrt();
    let angle = std::f64::consts::TAU * v;
    [ring * angle.cos(), ring * angle.sin(), z]
}

/// Packs balls in a ball, in batches: the first ball of a batch where there's room nearest a
/// given point, or else nearest the middle of the balls so far (by volume), and the rest of the
/// batch where there's room nearest that first ball, so that each batch makes a ball of its own,
/// and the earlier balls of it, as the larger when they go largest first, are inside
#[pyclass]
pub struct BallPacker {
    balls: Balls,
    // The volume of the balls so far (as their radii cubed), and its moment, for their middle
    volume: f64,
    moment: [f64; 3],
    t: usize,
}

impl BallPacker {
    /// Where a ball of radius `r` first has room out from `origin`, from `from` on, the nearest
    /// of a few directions
    fn nearest(&mut self, origin: [f64; 3], from: f64, r: f64) -> [f64; 3] {
        let mut best: Option<[f64; 3]> = None;
        let mut beyond = f64::INFINITY;
        let mut tried = 0;
        while tried < TRIES || best.is_none() {
            let u = direction(self.t);
            self.t += 1;
            tried += 1;
            if let Some(d) = self.balls.room(origin, u, from, beyond, r) {
                beyond = d;
                best = Some([0, 1, 2].map(|i| origin[i] + u[i] * d));
            }
        }
        best.expect("room")
    }

    fn place(&mut self, radii: &[f64], near: Option<[f64; 3]>) -> Vec<[f64; 3]> {
        let mut out: Vec<[f64; 3]> = Vec::with_capacity(radii.len());
        let mut volume: f64 = 0.0;
        for &r in radii {
            let r = r.max(self.balls.least * 1e-3);
            let at = if let Some(&first) = out.first() {
                // The batch so far fills at least a ball this large, so the search starts
                // inside it, where there may be a hole
                let from = ((volume / DENSEST).cbrt() - 2.0 * r).max(0.0);
                self.nearest(first, from, r)
            } else if let Some(point) = near {
                self.nearest(point, 0.0, r)
            } else if self.volume > 0.0 {
                // Likewise out from the middle of all the balls so far
                let from = ((self.volume / DENSEST).cbrt() - 2.0 * r).max(0.0);
                self.nearest(self.moment.map(|m| m / self.volume), from, r)
            } else {
                [0.0; 3]
            };
            self.balls.add(at, r);
            out.push(at);
            let v = r * r * r;
            volume += v;
            self.volume += v;
            for (m, a) in self.moment.iter_mut().zip(at) {
                *m += v * a;
            }
        }
        out
    }
}

#[pymethods]
impl BallPacker {
    /// # Arguments
    /// * `least` - The radius of the smallest balls to come, which sizes the grid they're kept in
    #[new]
    fn new(least: f64) -> PyResult<Self> {
        if !(least.is_finite() && least > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "least must be finite and positive",
            ));
        }
        Ok(BallPacker {
            balls: Balls::new(least),
            volume: 0.0,
            moment: [0.0; 3],
            t: 0,
        })
    }

    /// Packs a batch of balls among those packed before
    ///
    /// # Arguments
    /// * `radii` - The balls' radii, in the order they're packed, each with half the gap to keep
    ///   around it
    /// * `near` - The point to put the first of them nearest, or the middle if `None`
    ///
    /// # Returns
    /// The centers of the balls, the very first ball packed at the origin
    #[pyo3(signature = (radii, near=None))]
    fn pack(
        &mut self,
        radii: Vec<f64>,
        near: Option<(f64, f64, f64)>,
    ) -> PyResult<Vec<(f64, f64, f64)>> {
        if radii.iter().any(|r| !(r.is_finite() && *r >= 0.0)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "radii must be finite and not negative",
            ));
        }
        let near = near.map(|p| [p.0, p.1, p.2]);
        if near.is_some_and(|p| p.iter().any(|v| !v.is_finite())) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "near must be finite",
            ));
        }
        Ok(self
            .place(&radii, near)
            .into_iter()
            .map(|c| (c[0], c[1], c[2]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_packed_balls_do_not_overlap_and_make_a_ball() {
        let mut radii = vec![10.0, 6.0, 6.0, 3.0];
        radii.extend(std::iter::repeat_n(0.6, 3000));
        let p = BallPacker::new(0.6).unwrap().place(&radii, None);
        assert_eq!(p[0], [0.0; 3]);
        for i in 0..p.len() {
            for j in 0..i {
                let d = (0..3)
                    .map(|k| (p[i][k] - p[j][k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(d >= (radii[i] + radii[j]) * (1.0 - 1e-6), "{i} {j}");
            }
        }
        // As round one way as another
        let spread = |k: usize| {
            let m = p.iter().map(|c| c[k]).sum::<f64>() / p.len() as f64;
            (p.iter().map(|c| (c[k] - m).powi(2)).sum::<f64>() / p.len() as f64).sqrt()
        };
        let s: Vec<f64> = (0..3).map(spread).collect();
        let (lo, hi) = (
            s.iter().cloned().fold(f64::MAX, f64::min),
            s.iter().cloned().fold(0.0, f64::max),
        );
        assert!(lo / hi > 0.85, "{s:?}");
    }

    #[test]
    fn test_a_batch_packs_around_its_first_ball() {
        let mut packer = BallPacker::new(1.0).unwrap();
        let first = packer.place(&[1.0; 300], None);
        let batch = packer.place(&[1.0; 100], Some([0.0, 0.0, 0.0]));
        let far = packer.place(&[1.0; 100], Some([50.0, 0.0, 0.0]));
        let dist =
            |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
        let all: Vec<[f64; 3]> = first.iter().chain(&batch).chain(&far).copied().collect();
        for i in 0..all.len() {
            for j in 0..i {
                assert!(dist(all[i], all[j]) >= 2.0 * (1.0 - 1e-6), "{i} {j}");
            }
        }
        // Where there's room, the batch starts at the point, and keeps to a ball around it
        assert_eq!(far[0], [50.0, 0.0, 0.0]);
        assert!(far.iter().all(|&c| dist(c, far[0]) < 12.0));
        // Where there isn't, it starts at the nearest room, at the ball's edge
        let edge = first.iter().map(|&c| dist(c, [0.0; 3])).fold(0.0, f64::max);
        assert!(dist(batch[0], [0.0; 3]) <= edge + 2.0);
        assert!(batch.iter().all(|&c| dist(c, batch[0]) < 12.0));
    }

    #[test]
    fn test_compensated_sum_matches_python() {
        // Python 3.12 and later: sum([1e16, 1.0, -1e16]) == 1.0, where a plain sum gives 0.0
        assert_eq!(py_sum(&[1e16, 1.0, -1e16], true), 1.0);
        assert_eq!(py_sum(&[1e16, 1.0, -1e16], false), 0.0);
        assert_eq!(py_sum(&[0.1; 10], true), 1.0);
        assert_eq!(py_sum(&[0.1; 10], false), 0.9999999999999999);
        assert_eq!(py_sum(&[], true), 0.0);
    }
}
