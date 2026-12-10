//! Node vectors (embeddings) and exact similarity search over them.
//!
//! A `Vector` is an immutable array of `f32`, kept as an attribute value like any other, so it goes
//! wherever attributes go: every method that copies or derives a graph carries it without knowing
//! about it. The searches gather the vectors (under the GIL), then compare them in parallel with
//! the GIL released. Sums are taken in `f64`, in a fixed order, so results are deterministic, and a
//! vector's cosine similarity with itself is exactly 1.

use crate::graph::Graph;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PySlice, PyString, PyTuple};
use rayon::prelude::*;
use std::cmp::Ordering;

/// A fixed list of numbers, such as an embedding of a node's description.
///
/// `Graph.set_node_vectors()` gives nodes a `Vector` each, from a matrix or a dict, and
/// `vector_search()`, `add_knn_edges()` and `find_duplicate_nodes(method="vector")` compare them.
/// A `Vector` can also be made from any sequence of numbers (a list, a tuple, a 1-D NumPy array)
/// and given to a node like any other attribute value.
///
/// The numbers are kept as 32-bit floats, as embedding models write them, so a vector takes half
/// the memory of a list of Python floats; reading one back gives the shortest decimal for each
/// float, so `0.1` comes back as `0.1`. A `Vector` can't be changed once made.
///
/// It's an ordinary attribute value, so it goes wherever attributes go: into subgraphs, through
/// merges and upserts, out to NetworkX and igraph, and into Parquet files and back. In a
/// DataFrame, vectors are an `Array(Float32, n)` column, and that's the column type that comes
/// into a graph as vectors. Text formats (node-link JSON, GraphML, GEXF, Cypher) write a vector
/// as a list of numbers.
///
/// Its length is `len()`, it takes indexes and slices (a slice is a list), and two vectors with
/// the same numbers are equal and hash alike. `tolist()` gives the numbers as a list, and
/// `numpy.asarray()` as a `float32` array.
///
/// Parameters
/// ----------
/// values
///     The numbers: an iterable of ints and floats, or another `Vector`. There must be at least
///     one, and each must be finite and within the range of a 32-bit float.
///
/// Raises
/// ------
/// TypeError
///     If `values` isn't an iterable of numbers (a string, say).
/// ValueError
///     If `values` is empty, or holds NaN, an infinity or a number too large for a 32-bit float.
///
/// See Also
/// --------
/// Graph.set_node_vectors : Give nodes vectors, such as embeddings of their descriptions.
/// Graph.vector_search : Find the nodes whose vectors are nearest a query.
/// Graph.add_knn_edges : Join each node to the nodes whose vectors are nearest its own.
///
/// Examples
/// --------
/// ```{python}
/// import edgecase as ec
///
/// v = ec.Vector([0.1, 0.2, 0.3])
/// v
/// ```
///
/// It works like a short list that can't change:
///
/// ```{python}
/// len(v), v[0], v[1:], v.tolist()
/// ```
///
/// A vector is an attribute value, so a node can hold one under any name:
///
/// ```{python}
/// carol = ec.Graph().add_node("Scrooge", embedding=v)
/// carol.get_node("Scrooge").attributes
/// ```
///
/// Long vectors show their first and last numbers:
///
/// ```{python}
/// ec.Vector(range(384))
/// ```
#[pyclass(frozen, module = "edgecase", name = "Vector", sequence)]
pub struct Vector {
    data: Box<[f32]>,
    /// The squared length, summed by `dot()` itself, so `dot(a, a)` equals it exactly
    norm2: f64,
}

/// How many sums `dot()` and `distance()` keep at once, enough for the CPU to add several in
/// parallel
const LANES: usize = 8;

/// The lanes' sums added in a fixed order
#[inline]
fn total(lanes: [f64; LANES]) -> f64 {
    let [a, b, c, d, e, f, g, h] = lanes;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

/// The dot product, summed in `f64` over `LANES` lanes in a fixed order
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut lanes = [0.0f64; LANES];
    let (xs, ys) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (x_rest, y_rest) = (xs.remainder(), ys.remainder());
    for (x, y) in xs.zip(ys) {
        for k in 0..LANES {
            lanes[k] += x[k] as f64 * y[k] as f64;
        }
    }
    let mut sum = total(lanes);
    for (x, y) in x_rest.iter().zip(y_rest) {
        sum += *x as f64 * *y as f64;
    }
    sum
}

/// The Euclidean distance, summed like `dot()`
#[inline]
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let mut lanes = [0.0f64; LANES];
    let (xs, ys) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (x_rest, y_rest) = (xs.remainder(), ys.remainder());
    for (x, y) in xs.zip(ys) {
        for k in 0..LANES {
            let d = x[k] as f64 - y[k] as f64;
            lanes[k] += d * d;
        }
    }
    let mut sum = total(lanes);
    for (x, y) in x_rest.iter().zip(y_rest) {
        let d = *x as f64 - *y as f64;
        sum += d * d;
    }
    sum.sqrt()
}

impl Vector {
    fn from_data(data: Box<[f32]>) -> Self {
        let norm2 = dot(&data, &data);
        Vector { data, norm2 }
    }

    /// Check that every value is finite and that there's at least one
    fn checked(data: Vec<f32>, row: Option<usize>) -> PyResult<Self> {
        let at = row.map_or(String::new(), |r| format!(" (row {r})"));
        if data.is_empty() {
            return Err(PyValueError::new_err(format!(
                "a Vector needs at least one value{at}"
            )));
        }
        if let Some(i) = data.iter().position(|x| !x.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "a Vector's values must be finite 32-bit floats; value {i}{at} is {}",
                data[i]
            )));
        }
        Ok(Vector::from_data(data.into_boxed_slice()))
    }

    pub fn values(&self) -> &[f32] {
        &self.data
    }

    fn to_bytes(&self) -> Vec<u8> {
        self.data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn short(x: f32) -> String {
        // As Python writes the float: 0.1, 1.0, 1e-10
        format!("{:?}", py_float(x))
    }
}

/// The shortest decimal that reads back as `x`, as a Python float: `0.1`, not `0.10000000149011612`
fn py_float(x: f32) -> f64 {
    format!("{x}").parse().unwrap_or(x as f64)
}

fn floats_from_le(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[pymethods]
impl Vector {
    #[new]
    fn new(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(vector) = values.downcast::<Vector>() {
            let v = vector.get();
            return Ok(Vector {
                data: v.data.clone(),
                norm2: v.norm2,
            });
        }
        if values.is_instance_of::<PyString>() || values.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "a Vector is made from a sequence of numbers, not {}",
                values.get_type().name()?
            )));
        }
        let items = values.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "a Vector is made from a sequence of numbers; got {}",
                values
                    .get_type()
                    .name()
                    .map_or("value".into(), |n| n.to_string())
            ))
        })?;
        let mut data = Vec::new();
        for item in items {
            let item = item?;
            let x: f64 = item.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "a Vector holds numbers; got {}",
                    item.repr().map_or("a value".into(), |r| r.to_string())
                ))
            })?;
            if x.is_finite() && !(x as f32).is_finite() {
                return Err(PyValueError::new_err(format!(
                    "a Vector holds 32-bit floats; value {} ({x:?}) is too large for one",
                    data.len()
                )));
            }
            data.push(x as f32);
        }
        Vector::checked(data, None)
    }

    /// A Vector from the little-endian bytes of its `f32` values (for pickling)
    #[staticmethod]
    fn _from_bytes(data: &[u8]) -> PyResult<Self> {
        if data.len() % 4 != 0 {
            return Err(PyValueError::new_err(
                "a Vector's bytes must be a whole number of 32-bit floats",
            ));
        }
        Vector::checked(floats_from_le(data), None)
    }

    fn __len__(&self) -> usize {
        self.data.len()
    }

    fn __getitem__(&self, py: Python<'_>, index: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let n = self.data.len() as isize;
        if let Ok(slice) = index.downcast::<PySlice>() {
            let found = slice.indices(n)?;
            let mut out = Vec::new();
            let mut i = found.start;
            while (found.step > 0 && i < found.stop) || (found.step < 0 && i > found.stop) {
                out.push(py_float(self.data[i as usize]));
                i += found.step;
            }
            return Ok(PyList::new(py, out)?.into_any().unbind());
        }
        let i: isize = index
            .extract()
            .map_err(|_| PyTypeError::new_err("Vector indices must be integers or slices"))?;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "Vector index out of range",
            ));
        }
        Ok(py_float(self.data[j as usize])
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<PyObject> {
        let list = PyList::new(py, self.data.iter().map(|&x| py_float(x)))?;
        Ok(list.try_iter()?.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        let n = self.data.len();
        if n <= 6 {
            let values: Vec<String> = self.data.iter().map(|&x| Vector::short(x)).collect();
            format!("Vector([{}])", values.join(", "))
        } else {
            let head: Vec<String> = self.data[..3].iter().map(|&x| Vector::short(x)).collect();
            format!(
                "Vector([{}, ..., {}], dim={n})",
                head.join(", "),
                Vector::short(self.data[n - 1])
            )
        }
    }

    fn __richcmp__(&self, py: Python<'_>, other: &Bound<'_, PyAny>, op: CompareOp) -> PyObject {
        let Ok(other) = other.downcast::<Vector>() else {
            return py.NotImplemented();
        };
        let same = self.data == other.get().data;
        match op {
            CompareOp::Eq => same
                .into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            CompareOp::Ne => (!same)
                .into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            _ => py.NotImplemented(),
        }
    }

    fn __hash__(&self) -> u64 {
        // FNV-1a over the bits, with -0.0 read as 0.0 since they compare equal
        let mut hash: u64 = 0xcbf29ce484222325;
        for &x in self.data.iter() {
            let bits = if x == 0.0 { 0 } else { x.to_bits() };
            for byte in bits.to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        hash
    }

    /// The values as a list of Python floats.
    fn tolist(&self) -> Vec<f64> {
        self.data.iter().map(|&x| py_float(x)).collect()
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<PyObject>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "a Vector can't be viewed as an array without a copy",
            ));
        }
        let numpy = py.import("numpy")?;
        let bytes = PyBytes::new(py, &self.to_bytes());
        let mut array = numpy
            .call_method1("frombuffer", (bytes, "<f4"))?
            .call_method0("copy")?;
        if let Some(dtype) = dtype {
            array = array.call_method1("astype", (dtype,))?;
        }
        Ok(array.unbind())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let rebuild = py.get_type::<Vector>().getattr("_from_bytes")?;
        let args = PyTuple::new(py, [PyBytes::new(py, &self.to_bytes())])?;
        PyTuple::new(py, [rebuild.into_any(), args.into_any()])
    }

    fn __copy__(slf: PyRef<'_, Self>) -> Py<Self> {
        slf.into()
    }

    #[pyo3(signature = (_memo=None))]
    fn __deepcopy__(slf: PyRef<'_, Self>, _memo: Option<PyObject>) -> Py<Self> {
        slf.into()
    }
}

/// `n` Vectors of `dim` values each, from the little-endian bytes of an `n` by `dim` matrix of
/// `f32` in row order.
#[pyfunction]
pub fn vectors_from_bytes(data: &[u8], dim: usize) -> PyResult<Vec<Vector>> {
    if dim == 0 || data.len() % (4 * dim) != 0 {
        return Err(PyValueError::new_err(format!(
            "{} bytes aren't a whole number of rows of {dim} 32-bit floats",
            data.len()
        )));
    }
    data.chunks_exact(4 * dim)
        .enumerate()
        .map(|(row, bytes)| Vector::checked(floats_from_le(bytes), Some(row)))
        .collect()
}

/// The little-endian bytes of Vectors of one dimension, one after the other.
#[pyfunction]
pub fn vectors_to_bytes<'py>(
    py: Python<'py>,
    vectors: Vec<Py<Vector>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let dim = vectors.first().map_or(0, |v| v.get().data.len());
    let mut out = Vec::with_capacity(vectors.len() * dim * 4);
    for v in &vectors {
        let v = v.get();
        if v.data.len() != dim {
            return Err(PyValueError::new_err(
                "the Vectors must all have the same length",
            ));
        }
        out.extend(v.data.iter().flat_map(|x| x.to_le_bytes()));
    }
    Ok(PyBytes::new(py, &out))
}

/// A node's label, or its ID if it has none, for error messages
fn node_name(graph: &Graph, id: u64) -> String {
    match graph.node_by_id(id).and_then(|n| n.label.clone()) {
        Some(label) => format!("{label:?}"),
        None => id.to_string(),
    }
}

/// The IDs and Vectors of the nodes (all of them in ID order, or `ids` in their order) that have a
/// Vector in the attribute `name`, all of one dimension. Nodes without it, or with it `None`, are
/// left out; any other value is a `TypeError`.
#[pyfunction]
#[pyo3(signature = (graph, name, ids=None))]
pub fn node_vectors(
    py: Python<'_>,
    graph: &Graph,
    name: &str,
    ids: Option<Vec<u64>>,
) -> PyResult<(Vec<u64>, Vec<Py<Vector>>)> {
    let ids = ids.unwrap_or_else(|| graph.sorted_node_ids());
    let mut found_ids = Vec::new();
    let mut found = Vec::new();
    let mut first: Option<(u64, usize)> = None;
    let key = PyString::new(py, name);
    for id in ids {
        let Some(node) = graph.node_by_id(id) else {
            continue;
        };
        let Some(attrs) = node.attributes.as_ref() else {
            continue;
        };
        let Some(value) = attrs.bind(py).get_item(&key)? else {
            continue;
        };
        if value.is_none() {
            continue;
        }
        let vector = value.downcast::<Vector>().map_err(|_| {
            PyTypeError::new_err(format!(
                "node {}'s {name:?} is a {}, not a Vector; set_node_vectors() stores vectors",
                node_name(graph, id),
                value
                    .get_type()
                    .name()
                    .map_or("value".into(), |n| n.to_string())
            ))
        })?;
        let dim = vector.get().data.len();
        match first {
            None => first = Some((id, dim)),
            Some((other, d)) if d != dim => {
                return Err(PyValueError::new_err(format!(
                    "the {name:?} vectors must all have the same length, but node {}'s has {d} \
                     values and node {}'s has {dim}",
                    node_name(graph, other),
                    node_name(graph, id)
                )));
            }
            _ => {}
        }
        found_ids.push(id);
        found.push(vector.clone().unbind());
    }
    Ok((found_ids, found))
}

#[derive(Clone, Copy)]
enum Metric {
    Cosine,
    Dot,
    Euclidean,
}

impl Metric {
    fn parse(metric: &str) -> PyResult<Self> {
        match metric {
            "cosine" => Ok(Metric::Cosine),
            "dot" => Ok(Metric::Dot),
            "euclidean" => Ok(Metric::Euclidean),
            _ => Err(PyValueError::new_err(format!(
                "metric= must be 'cosine', 'dot' or 'euclidean'; got {metric:?}"
            ))),
        }
    }

    /// A similarity (higher is closer) or, for Euclidean, a distance (lower is closer)
    #[inline]
    fn score(self, a: &Vector, b: &Vector) -> f64 {
        match self {
            Metric::Cosine => {
                let denominator = (a.norm2 * b.norm2).sqrt();
                if denominator == 0.0 {
                    0.0
                } else {
                    (dot(&a.data, &b.data) / denominator).clamp(-1.0, 1.0)
                }
            }
            Metric::Dot => dot(&a.data, &b.data),
            Metric::Euclidean => distance(&a.data, &b.data),
        }
    }

    /// Whether `x` is closer than `y`, with ties going to the smaller index
    #[inline]
    fn order(self, x: (usize, f64), y: (usize, f64)) -> Ordering {
        let by_score = match self {
            Metric::Euclidean => x.1.total_cmp(&y.1),
            _ => y.1.total_cmp(&x.1),
        };
        by_score.then(x.0.cmp(&y.0))
    }

    /// Whether a score is within a threshold: at least it, or for a distance at most it
    #[inline]
    fn within(self, score: f64, threshold: Option<f64>) -> bool {
        match (self, threshold) {
            (_, None) => true,
            (Metric::Euclidean, Some(t)) => score <= t,
            (_, Some(t)) => score >= t,
        }
    }
}

fn check_dims(vectors: &[Py<Vector>], dim: usize, what: &str) -> PyResult<()> {
    if let Some(v) = vectors.iter().find(|v| v.get().data.len() != dim) {
        return Err(PyValueError::new_err(format!(
            "{what} {dim} values, but the vectors searched have {}",
            v.get().data.len()
        )));
    }
    Ok(())
}

fn first_dim(vectors: &[Py<Vector>]) -> usize {
    vectors.first().map_or(0, |v| v.get().data.len())
}

/// The `k` closest of `scored` (all of them with `k=None`), closest first
fn closest(mut scored: Vec<(usize, f64)>, k: Option<usize>, metric: Metric) -> Vec<(usize, f64)> {
    if let Some(k) = k {
        if k == 0 {
            return Vec::new();
        }
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, |x, y| metric.order(*x, *y));
            scored.truncate(k);
        }
    }
    scored.sort_unstable_by(|x, y| metric.order(*x, *y));
    scored
}

/// The indices of the `k` vectors closest to `query` and their scores, closest first, with ties
/// in index order. `skip` is left out (the query node itself), and so is anything beyond
/// `threshold`.
#[pyfunction]
#[pyo3(signature = (vectors, query, k, metric, threshold=None, skip=None))]
pub fn vector_top_k(
    py: Python<'_>,
    vectors: Vec<Py<Vector>>,
    query: Py<Vector>,
    k: Option<usize>,
    metric: &str,
    threshold: Option<f64>,
    skip: Option<usize>,
) -> PyResult<Vec<(usize, f64)>> {
    let metric = Metric::parse(metric)?;
    check_dims(&vectors, query.get().data.len(), "the query has")?;
    Ok(py.allow_threads(|| {
        let q = query.get();
        let scored: Vec<(usize, f64)> = vectors
            .par_iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != skip)
            .map(|(i, v)| (i, metric.score(q, v.get())))
            .filter(|&(_, s)| metric.within(s, threshold))
            .collect();
        closest(scored, k, metric)
    }))
}

/// The pairs `(i, j, score)` with `i < j` where either is among the other's `k` closest (within
/// `threshold`), each pair once, sorted by `(i, j)`.
#[pyfunction]
#[pyo3(signature = (vectors, k, metric, threshold=None))]
pub fn vector_knn_pairs(
    py: Python<'_>,
    vectors: Vec<Py<Vector>>,
    k: usize,
    metric: &str,
    threshold: Option<f64>,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let metric = Metric::parse(metric)?;
    check_dims(&vectors, first_dim(&vectors), "the first vector has")?;
    Ok(py.allow_threads(|| {
        let mut pairs: Vec<(usize, usize, f64)> = (0..vectors.len())
            .into_par_iter()
            .flat_map_iter(|i| {
                let a = vectors[i].get();
                let scored: Vec<(usize, f64)> = vectors
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(j, v)| (j, metric.score(a, v.get())))
                    .filter(|&(_, s)| metric.within(s, threshold))
                    .collect();
                closest(scored, Some(k), metric)
                    .into_iter()
                    .map(move |(j, s)| (i.min(j), i.max(j), s))
            })
            .collect();
        pairs.sort_unstable_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
        pairs.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
        pairs
    }))
}

/// The pairs `(i, j, similarity)` with `i < j`, in the same block, whose cosine similarity is at
/// least `threshold`, sorted by `(i, j)`.
#[pyfunction]
pub fn similar_vector_pairs(
    py: Python<'_>,
    vectors: Vec<Py<Vector>>,
    blocks: Vec<u64>,
    threshold: f64,
) -> PyResult<Vec<(usize, usize, f64)>> {
    if vectors.len() != blocks.len() {
        return Err(PyValueError::new_err(
            "vectors and blocks must have the same length",
        ));
    }
    check_dims(&vectors, first_dim(&vectors), "the first vector has")?;
    Ok(py.allow_threads(|| {
        let mut order: Vec<usize> = (0..vectors.len()).collect();
        order.sort_by_key(|&i| (blocks[i], i));
        let (order, vectors, blocks) = (&order, &vectors, &blocks);
        let mut pairs: Vec<(usize, usize, f64)> = (0..order.len())
            .into_par_iter()
            .flat_map_iter(|p| {
                let i = order[p];
                let a = vectors[i].get();
                order[p + 1..]
                    .iter()
                    .take_while(move |&&j| blocks[j] == blocks[i])
                    .filter_map(move |&j| {
                        let s = Metric::Cosine.score(a, vectors[j].get());
                        (s >= threshold).then_some((i.min(j), i.max(j), s))
                    })
            })
            .collect();
        pairs.sort_unstable_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
        pairs
    }))
}

/// The sum of `term(i)` for `i` below `n`, over `LANES` lanes in the order `dot()` sums, so that
/// the values of `Vector`s widened to `f64` give `dot()`'s result exactly
#[inline]
fn lane_sum(n: usize, term: impl Fn(usize) -> f64) -> f64 {
    let mut lanes = [0.0f64; LANES];
    let whole = n - n % LANES;
    for start in (0..whole).step_by(LANES) {
        for (k, lane) in lanes.iter_mut().enumerate() {
            *lane += term(start + k);
        }
    }
    let mut sum = total(lanes);
    for i in whole..n {
        sum += term(i);
    }
    sum
}

/// A list of numbers that `read_similarity_values()` has read for `vector_similarity()`, so that
/// a query vector that every row is compared with is read once, not once a row. Only the
/// Cypher evaluator makes these; they aren't Cypher values.
#[pyclass(frozen, module = "edgecase._core")]
pub struct SimilarityValues {
    data: Vec<f64>,
}

/// A list or tuple of numbers read as `vector_similarity()` reads it, or `None` when it isn't
/// one that `vector_similarity()` takes (the caller then passes the value itself, for the error).
#[pyfunction]
pub fn read_similarity_values(value: &Bound<'_, PyAny>) -> Option<SimilarityValues> {
    if value.is_instance_of::<Vector>() {
        return None;
    }
    similarity_values(value).map(|data| SimilarityValues { data })
}

/// The values of a `Vector`, or of a list or tuple of ints and floats (not booleans), as `f64`;
/// `None` when they aren't all finite numbers, or there are none
fn similarity_values(value: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    if let Ok(vector) = value.downcast::<Vector>() {
        return Some(vector.get().data.iter().map(|&x| x as f64).collect());
    }
    if let Ok(read) = value.downcast::<SimilarityValues>() {
        return Some(read.get().data.clone());
    }
    fn number(item: Bound<'_, PyAny>) -> Option<f64> {
        // floats first, since a query vector is a list of them
        let x = if let Ok(float) = item.downcast_exact::<PyFloat>() {
            float.value()
        } else if item.is_instance_of::<PyBool>()
            || !(item.is_instance_of::<PyInt>() || item.is_instance_of::<PyFloat>())
        {
            return None;
        } else {
            item.extract::<f64>().ok()?
        };
        Some(x).filter(|x| x.is_finite())
    }
    let found: Option<Vec<f64>> = if let Ok(list) = value.downcast::<PyList>() {
        list.iter().map(number).collect()
    } else if let Ok(tuple) = value.downcast::<PyTuple>() {
        tuple.iter().map(number).collect()
    } else {
        None
    };
    found.filter(|values| !values.is_empty())
}

/// Cypher's `vector.similarity.cosine(a, b)` (`metric="cosine"`), `(1 + cos) / 2`, or
/// `vector.similarity.euclidean(a, b)`, `1 / (1 + d²)`, as Neo4j scores them, of two `Vector`s or
/// lists of numbers, computed in `f64`; `None` for the cosine of a zero vector. Anything else
/// (values that aren't finite numbers, no values, or two lengths) is a `ValueError`, which the
/// caller explains.
#[pyfunction]
pub fn vector_similarity(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    metric: &str,
) -> PyResult<Option<f64>> {
    let (Some(x), Some(y)) = (similarity_values(a), similarity_values(b)) else {
        return Err(PyValueError::new_err("not two vectors of finite numbers"));
    };
    if x.len() != y.len() {
        return Err(PyValueError::new_err("vectors of different lengths"));
    }
    let n = x.len();
    match metric {
        "cosine" => {
            let cosine = |x: &[f64], y: &[f64]| {
                let denominator =
                    (lane_sum(n, |i| x[i] * x[i]) * lane_sum(n, |i| y[i] * y[i])).sqrt();
                lane_sum(n, |i| x[i] * y[i]) / denominator
            };
            let mut cos = cosine(&x, &y);
            if !cos.is_finite() {
                // a zero vector, or values so large or small that the sums of their squares
                // overflow or vanish; the vectors scaled to a largest value of 1 have the same
                // cosine
                let top = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let (tx, ty) = (top(&x), top(&y));
                if tx == 0.0 || ty == 0.0 {
                    return Ok(None);
                }
                let scaled = |v: &[f64], t: f64| v.iter().map(|x| x / t).collect::<Vec<f64>>();
                cos = cosine(&scaled(&x, tx), &scaled(&y, ty));
            }
            Ok(Some((1.0 + cos.clamp(-1.0, 1.0)) / 2.0))
        }
        "euclidean" => {
            let d2 = lane_sum(n, |i| (x[i] - y[i]) * (x[i] - y[i]));
            Ok(Some(1.0 / (1.0 + d2)))
        }
        _ => Err(PyValueError::new_err(format!(
            "metric must be 'cosine' or 'euclidean'; got {metric:?}"
        ))),
    }
}

/// Cypher's `db.index.vector.queryNodes()` over `vectors`: the indices of the `k` with the highest
/// cosine scores with `query`, as Neo4j scores them, `(1 + cos) / 2`, highest first, with ties in
/// index order. Zero vectors are left out, as a Neo4j cosine index leaves them out, and a zero
/// query is a `ValueError`.
#[pyfunction]
pub fn vector_index_query(
    py: Python<'_>,
    vectors: Vec<Py<Vector>>,
    query: Py<Vector>,
    k: usize,
) -> PyResult<Vec<(usize, f64)>> {
    let q = query.get();
    if q.norm2 == 0.0 {
        return Err(PyValueError::new_err(
            "the query is a zero vector, which has no cosine similarity",
        ));
    }
    check_dims(&vectors, q.data.len(), "the query has")?;
    Ok(py.allow_threads(|| {
        let scored: Vec<(usize, f64)> = vectors
            .par_iter()
            .enumerate()
            .filter(|(_, v)| v.get().norm2 != 0.0)
            .map(|(i, v)| (i, (1.0 + Metric::Cosine.score(q, v.get())) / 2.0))
            .collect();
        closest(scored, Some(k), Metric::Cosine)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(values: &[f32]) -> Vector {
        Vector::from_data(values.to_vec().into_boxed_slice())
    }

    #[test]
    fn dot_and_distance() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [5.0, 4.0, 3.0, 2.0, 1.0];
        assert_eq!(dot(&a, &b), 35.0);
        assert_eq!(distance(&a, &a), 0.0);
        assert!((distance(&a, &b) - 40f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn a_vector_is_exactly_like_itself() {
        let a = vector(&[0.1, -0.7, 0.33, 2.5, 1e-3, 7.0, -0.25]);
        assert_eq!(Metric::Cosine.score(&a, &a), 1.0);
        let zero = vector(&[0.0, 0.0]);
        assert_eq!(Metric::Cosine.score(&zero, &zero), 0.0);
    }

    #[test]
    fn lane_sums_are_the_sums_of_dot() {
        let a: Vec<f32> = (0..19).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..19).map(|i| (i as f32 * 0.11).cos()).collect();
        let (x, y): (Vec<f64>, Vec<f64>) = (
            a.iter().map(|&v| v as f64).collect(),
            b.iter().map(|&v| v as f64).collect(),
        );
        assert_eq!(lane_sum(19, |i| x[i] * y[i]), dot(&a, &b));
        assert_eq!(
            lane_sum(19, |i| (x[i] - y[i]) * (x[i] - y[i])).sqrt(),
            distance(&a, &b)
        );
    }

    #[test]
    fn closest_breaks_ties_by_index() {
        let scored = vec![(3, 0.5), (1, 0.9), (2, 0.5), (0, 0.1)];
        assert_eq!(
            closest(scored.clone(), Some(3), Metric::Cosine),
            vec![(1, 0.9), (2, 0.5), (3, 0.5)]
        );
        assert_eq!(
            closest(scored, None, Metric::Euclidean),
            vec![(0, 0.1), (2, 0.5), (3, 0.5), (1, 0.9)]
        );
    }
}
