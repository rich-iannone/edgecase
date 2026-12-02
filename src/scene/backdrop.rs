// The whole graph that `plot(reduce=)` sums up, drawn faint behind the summary as one image: its
// backdrop. The summary's nodes place it. Those of a core, an ego network or a sample are nodes
// of the graph, and stay where the summary has them; each community of a summary of communities
// has its nodes spread around its node. The rest are placed a hop at a time out from those, each
// at the mean of its neighbors placed before it, give or take a random step
use super::raster;
use super::Scene;
use crate::algorithms::contraction::{undirected_adjacency, Blocks};
use crate::graph::Graph;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

/// The edges' width in pixels of the frame, and how much of what's behind it each one hides
const EDGE_WIDTH: f64 = 0.5;
const EDGE_OPACITY: f32 = 0.4;

/// The nodes' radius in pixels of the frame, and their opacity
const NODE_RADIUS: f64 = 0.6;
const NODE_OPACITY: f32 = 0.5;

/// How far a community's nodes spread around its node: their deviation, in its radii
const SPREAD: f64 = 1.5;

/// How far a node placed from its neighbors strays from their mean: the deviation, as a share of
/// the summary's median edge length, or of the space for each of its nodes where that is less
const STEP: f64 = 0.5;

/// A backdrop, drawn: each pixel's opacity, to be drawn in one color, as a mask in the SVG (see
/// `png()`) and under the edges in a PNG (see `Scene.png()`).
#[pyclass(module = "edgecase._core")]
pub struct Backdrop {
    width: u32,
    height: u32,
    pub(super) alpha: Vec<u8>,
    /// How many of the graph's nodes it placed, and how many of its edges join two of them
    #[pyo3(get)]
    placed: usize,
    #[pyo3(get)]
    edges: usize,
}

#[pymethods]
impl Backdrop {
    /// The size in pixels
    #[getter]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The backdrop as a PNG mask: white, at each pixel's opacity, indexed, which loses nothing
    fn png<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let png = py.allow_threads(|| {
            raster::Image {
                width: self.width,
                height: self.height,
                pixels: self.alpha.iter().flat_map(|&a| [255, a]).collect(),
                color: png::ColorType::GrayscaleAlpha,
                palette: Vec::new(),
            }
            .indexed()
            .png()
        });
        PyBytes::new(py, &png)
    }
}

/// The backdrop of `graph` behind `scene`, the summary of it that `plot(reduce=)` draws: an image
/// of `scene`'s frame at `scale` pixels to a pixel of it, as `Scene.png()` draws it, but for the
/// legend's column or band, which it leaves clear.
///
/// `anchors` has, for each of the scene's nodes, the graph's node that it is, or with `blocks`
/// (from `block_summary()`), the block that it stands for. `seed` seeds the random steps. The
/// nodes that no path joins to those of the summary aren't drawn, nor are their edges.
#[pyfunction]
#[pyo3(signature = (graph, scene, anchors, blocks=None, scale=2.0, seed=42))]
pub fn draw_backdrop(
    py: Python<'_>,
    graph: &Graph,
    scene: &Scene,
    anchors: Vec<u64>,
    blocks: Option<PyRef<'_, Blocks>>,
    scale: f64,
    seed: u64,
) -> PyResult<Backdrop> {
    // The summary's own, without the children of the blocks open
    let nodes = &scene.nodes;
    let (n, m) = scene.summary();
    if anchors.len() != n {
        return Err(PyValueError::new_err(format!(
            "anchors: one for each of the scene's {n} nodes, not {}",
            anchors.len()
        )));
    }
    let (width, height) = scene.raster_size(scale)?;
    let (ids, place, starts, ends) = undirected_adjacency(graph);

    // The nodes of the graph that the summary places, where, and how far they spread
    let mut anchored: Vec<(usize, [f64; 2], f64)> = Vec::new();
    match &blocks {
        None => {
            for (k, id) in anchors.iter().enumerate() {
                let Some(&v) = place.get(id) else {
                    return Err(PyValueError::new_err(format!(
                        "anchors: the graph has no node {id}"
                    )));
                };
                anchored.push((v, [nodes.x[k], nodes.y[k]], 0.0));
            }
        }
        Some(blocks) => {
            let count = blocks.blocks.iter().max().map_or(0, |&b| b + 1);
            let mut shown = vec![None; count];
            for (k, &b) in anchors.iter().enumerate() {
                match shown.get_mut(b as usize) {
                    Some(at) => *at = Some(k),
                    None => {
                        return Err(PyValueError::new_err(format!(
                            "anchors: there are {count} blocks, and no block {b}"
                        )))
                    }
                }
            }
            for (id, &b) in blocks.ids.iter().zip(&blocks.blocks) {
                if let (Some(k), Some(&v)) = (shown[b], place.get(id)) {
                    anchored.push((v, [nodes.x[k], nodes.y[k]], nodes.r[k] * SPREAD));
                }
            }
        }
    }

    // The step, from the summary's median edge length and the space for each of its nodes
    let (_, _, vw, vh) = scene.viewbox;
    let edges = &scene.edges;
    let mut lengths: Vec<f64> = (0..m)
        .filter(|&i| edges.src[i] != edges.tgt[i])
        .map(|i| {
            let (a, b) = (edges.src[i], edges.tgt[i]);
            (nodes.x[a] - nodes.x[b]).hypot(nodes.y[a] - nodes.y[b])
        })
        .filter(|d| d.is_finite())
        .collect();
    let spacing = (vw * vh / n.max(1) as f64).sqrt();
    let step = STEP
        * if lengths.is_empty() {
            spacing
        } else {
            let mid = lengths.len() / 2;
            let (_, m, _) = lengths.select_nth_unstable_by(mid, f64::total_cmp);
            m.min(spacing)
        };

    let view = raster::View::new(scene.viewbox, width, height);
    let clip = (
        ((scene.width - scene.legend_w) * scale).round().max(0.0) as u32,
        ((scene.height - scene.legend_h) * scale).round().max(0.0) as u32,
    );
    let backdrop = py.allow_threads(|| {
        let pos = place_nodes(&ids, &starts, &ends, &anchored, step, seed);
        let pts: Vec<[f32; 2]> = pos.par_iter().map(|&[x, y]| view.pt((x, y))).collect();
        let placed = |p: &[f32; 2]| p[0].is_finite() && p[1].is_finite();
        // Each edge once, from its lower end, and those that cross the image drawn
        let (w, h) = (width as f32, height as f32);
        let reach = 2.0;
        let pairs: Vec<(usize, usize)> = (0..ids.len())
            .into_par_iter()
            .flat_map_iter(|v| {
                ends[starts[v]..starts[v + 1]]
                    .iter()
                    .filter(move |&&u| u > v)
                    .map(move |&u| (v, u))
            })
            .filter(|&(v, u)| placed(&pts[v]) && placed(&pts[u]))
            .collect();
        let lines: Vec<[f32; 4]> = pairs
            .par_iter()
            .map(|&(v, u)| [pts[v][0], pts[v][1], pts[u][0], pts[u][1]])
            .filter(|&[x1, y1, x2, y2]| {
                x1.max(x2) >= -reach
                    && x1.min(x2) <= w + reach
                    && y1.max(y2) >= -reach
                    && y1.min(y2) <= h + reach
            })
            .collect();
        let dots: Vec<[f32; 2]> = pts
            .par_iter()
            .copied()
            .filter(|p| placed(p) && (-reach..=w + reach).contains(&p[0]))
            .filter(|p| (-reach..=h + reach).contains(&p[1]))
            .collect();
        let alpha = raster::backdrop(
            (width, height),
            clip,
            &lines,
            ((EDGE_WIDTH * scale) as f32, EDGE_OPACITY),
            &dots,
            ((NODE_RADIUS * scale) as f32, NODE_OPACITY),
        );
        Backdrop {
            width,
            height,
            alpha,
            placed: pts.iter().filter(|p| placed(p)).count(),
            edges: pairs.len(),
        }
    });
    Ok(backdrop)
}

/// The place of each node of the adjacency (as `undirected_adjacency()` gives it, with `ids` its
/// node IDs), or NaN for those that no path joins to `anchored`. Those of `anchored` are at their
/// place, give or take a random step of their deviation; the rest are placed a hop at a time
/// out from them, each at the mean of its neighbors placed before it, give or take a step of
/// `step`.
fn place_nodes(
    ids: &[u64],
    starts: &[usize],
    ends: &[usize],
    anchored: &[(usize, [f64; 2], f64)],
    step: f64,
    seed: u64,
) -> Vec<[f64; 2]> {
    let n = ids.len();
    let mut pos = vec![[f64::NAN; 2]; n];
    // The hop at which each node was placed
    let mut hop = vec![u32::MAX; n];
    let mut frontier = Vec::with_capacity(anchored.len());
    for &(v, [x, y], spread) in anchored {
        if hop[v] == 0 {
            continue;
        }
        let [dx, dy] = gauss(seed, ids[v]);
        pos[v] = [x + dx * spread, y + dy * spread];
        hop[v] = 0;
        frontier.push(v);
    }
    let mut at = 0;
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for &v in &frontier {
            for &u in &ends[starts[v]..starts[v + 1]] {
                if hop[u] == u32::MAX {
                    hop[u] = at + 1;
                    next.push(u);
                }
            }
        }
        let placed: Vec<[f64; 2]> = next
            .par_iter()
            .map(|&u| {
                let (mut sx, mut sy, mut count) = (0.0, 0.0, 0.0);
                for &w in &ends[starts[u]..starts[u + 1]] {
                    if hop[w] <= at {
                        sx += pos[w][0];
                        sy += pos[w][1];
                        count += 1.0;
                    }
                }
                let [dx, dy] = gauss(seed, ids[u]);
                [sx / count + dx * step, sy / count + dy * step]
            })
            .collect();
        for (&u, p) in next.iter().zip(placed) {
            pos[u] = p;
        }
        frontier = next;
        at += 1;
    }
    pos
}

/// SplitMix64's mixing of `z`
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Two independent standard normal numbers for node `id`, from `seed`, by Box and Muller's method:
/// the same for a node whatever the order it's placed in
fn gauss(seed: u64, id: u64) -> [f64; 2] {
    let a = mix(seed ^ mix(id));
    let b = mix(a);
    let unit = (1u64 << 53) as f64;
    let u = ((a >> 11) as f64 + 0.5) / unit;
    let t = (b >> 11) as f64 / unit * std::f64::consts::TAU;
    let r = (-2.0 * u.ln()).sqrt();
    [r * t.cos(), r * t.sin()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_are_placed_a_hop_at_a_time() {
        // A path 0-1-2-3 and a node 4 apart, from node 0 at the origin: each node is placed by
        // the one before it, the last stays unplaced
        let ids = [10, 11, 12, 13, 14];
        let starts = [0, 1, 3, 5, 6, 6];
        let ends = [1, 0, 2, 1, 3, 2];
        let pos = place_nodes(&ids, &starts, &ends, &[(0, [0.0, 0.0], 0.0)], 0.0, 1);
        assert_eq!(&pos[..4], &[[0.0, 0.0]; 4]);
        assert!(pos[4][0].is_nan() && pos[4][1].is_nan());
        // With a step, each strays from the one before by it
        let pos = place_nodes(&ids, &starts, &ends, &[(0, [5.0, 5.0], 0.0)], 1.0, 1);
        assert_eq!(pos[0], [5.0, 5.0]);
        for v in 1..4 {
            let [dx, dy] = gauss(1, ids[v]);
            assert_eq!(pos[v], [pos[v - 1][0] + dx, pos[v - 1][1] + dy]);
        }
    }

    #[test]
    fn a_node_goes_to_the_mean_of_those_before_it() {
        // 2 joins 0 and 1; 3 joins 2 only, so it is placed from 2, a hop later
        let ids = [0, 1, 2, 3];
        let starts = [0, 1, 2, 5, 6];
        let ends = [2, 2, 0, 1, 3, 2];
        let anchored = [(0, [0.0, 0.0], 0.0), (1, [4.0, 2.0], 0.0)];
        let pos = place_nodes(&ids, &starts, &ends, &anchored, 0.0, 7);
        assert_eq!(pos[2], [2.0, 1.0]);
        assert_eq!(pos[3], [2.0, 1.0]);
    }

    #[test]
    fn the_steps_are_standard_normal() {
        let draws: Vec<f64> = (0..20_000).flat_map(|id| gauss(42, id)).collect();
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let var = draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!(mean.abs() < 0.02, "{mean}");
        assert!((var - 1.0).abs() < 0.03, "{var}");
    }
}
