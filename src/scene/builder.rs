// The scene builder: it reads the nodes, edges and attribute values from the graph, works out
// the encodings (the colors of the groups and numeric scales, the sizes, widths and highlight
// levels), the fans of parallel edges and the tooltips, and fills a `Scene`, so that drawing a
// graph runs no Python for each node or edge. Each step follows what the Python renderer did, to
// the order of the colors in the table
use super::color::{darken, mix, Pair, Scale, Stop};
use super::css;
use super::geometry::{fit_viewbox, py_max, py_min};
use super::groups;
use super::labels;
use super::space::{Eye, Space, FADE_MAX, FADE_STEPS};
use super::stands;
use super::tips::{Cell, Tips};
use super::{
    Base, Controls, Edges, Filter, Labels, Members, Nodes, Opening, Scene, Selection, Unseen, World,
};
use crate::algorithms::levels::BlockTree;
use crate::graph::Graph;
use crate::layout::routing::route_edges;
use crate::temporal::moment;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

/// An attribute's value for each node or edge, None where it has none (or holds None)
type Values = Vec<Option<PyObject>>;

/// The most groups a legend's block lists
const LEGEND_MAX: usize = 12;

/// The opacity of the edges of the least value of `edge_opacity_by=`, as a share of that of
/// those of the most
const OPACITY_LEAST: f64 = 0.15;

/// The colors the encodings use, as (light, dark) pairs, from the Python renderer
#[derive(FromPyObject)]
pub struct SceneColors {
    #[pyo3(item)]
    node: Pair,
    #[pyo3(item)]
    edge: Pair,
    #[pyo3(item)]
    label: Pair,
    /// The background, which a soft node's fill is mixed with
    #[pyo3(item)]
    surface: Pair,
    /// No value on a scale
    #[pyo3(item)]
    missing: Pair,
    #[pyo3(item)]
    accent: Pair,
    #[pyo3(item)]
    muted_node: Pair,
    #[pyo3(item)]
    muted_label: Pair,
    /// Edges between groups, without `cross_community_color=`
    #[pyo3(item)]
    cross: Pair,
    #[pyo3(item)]
    sequential: Vec<Stop>,
    #[pyo3(item)]
    diverging: Vec<Stop>,
}

/// Color pairs, each held once, by index
#[derive(Clone, Default)]
struct Pairs {
    list: Vec<Pair>,
    ids: HashMap<Pair, usize>,
}

impl Pairs {
    fn id(&mut self, pair: Pair) -> usize {
        if let Some(&id) = self.ids.get(&pair) {
            return id;
        }
        self.ids.insert(pair.clone(), self.list.len());
        self.list.push(pair);
        self.list.len() - 1
    }

    fn same(&mut self, color: &str) -> usize {
        self.id((color.to_string(), color.to_string()))
    }
}

/// The scene's table of colors: the pairs in the order the scene first uses them
struct Table {
    colors: Vec<Pair>,
    of: Vec<Option<usize>>,
}

impl Table {
    fn index(&mut self, pairs: &Pairs, id: usize) -> usize {
        if id >= self.of.len() {
            self.of.resize(id + 1, None);
        }
        *self.of[id].get_or_insert_with(|| {
            self.colors.push(pairs.list[id].clone());
            self.colors.len() - 1
        })
    }
}

/// The distinct values of an attribute (as a dict holds keys, so `1` and `1.0` are one), and
/// which of them each node or edge has
struct Groups {
    of: Vec<Option<usize>>,
    firsts: Vec<PyObject>,
    // Whether a group's value equals itself, which NaN doesn't
    self_equal: Vec<bool>,
}

impl Groups {
    fn new(py: Python<'_>, values: &Values) -> PyResult<Self> {
        let index = PyDict::new(py);
        let mut groups = Groups {
            of: Vec::with_capacity(values.len()),
            firsts: Vec::new(),
            self_equal: Vec::new(),
        };
        for v in values {
            let Some(v) = v else {
                groups.of.push(None);
                continue;
            };
            let v = v.bind(py);
            let g = match index.get_item(v)? {
                Some(g) => g.extract()?,
                None => {
                    let g = groups.firsts.len();
                    index.set_item(v, g)?;
                    groups.firsts.push(v.clone().unbind());
                    groups.self_equal.push(v.eq(v)?);
                    g
                }
            };
            groups.of.push(Some(g));
        }
        Ok(groups)
    }

    /// Each group's place among them once sorted. Should they not all compare, the places are
    /// those that `list.sort()` leaves them in when it gives up
    fn ranks(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        let list = PyList::new(py, &self.firsts)?;
        if let Err(e) = list.sort() {
            if !e.is_instance_of::<PyTypeError>(py) {
                return Err(e);
            }
        }
        let place: FxHashMap<usize, usize> = list
            .iter()
            .enumerate()
            .map(|(k, v)| (v.as_ptr() as usize, k))
            .collect();
        Ok(self
            .firsts
            .iter()
            .map(|v| place[&(v.as_ptr() as usize)])
            .collect())
    }

    /// Each group's place among them, as the palette's `colors` go to them in turn: by value, or
    /// with more groups than colors (or than a legend lists), by size, the largest first and ties
    /// by value, so that the largest groups have the first colors and the legend's lines
    fn order(&self, py: Python<'_>, colors: usize) -> PyResult<Vec<usize>> {
        let ranks = self.ranks(py)?;
        if ranks.len() <= colors.min(LEGEND_MAX) {
            return Ok(ranks);
        }
        let mut size = vec![0usize; ranks.len()];
        for &g in self.of.iter().flatten() {
            size[g] += 1;
        }
        let mut by_size: Vec<usize> = (0..ranks.len()).collect();
        by_size.sort_by_key(|&g| (std::cmp::Reverse(size[g]), ranks[g]));
        let mut order = vec![0; ranks.len()];
        for (r, g) in by_size.into_iter().enumerate() {
            order[g] = r;
        }
        Ok(order)
    }

    /// The groups in sorted order
    fn sorted(&self, ranks: &[usize]) -> Vec<usize> {
        let mut order = vec![0; ranks.len()];
        for (g, &r) in ranks.iter().enumerate() {
            order[r] = g;
        }
        order
    }

    /// Whether elements `i` and `j` have a value, and the same one
    fn same(&self, i: usize, j: usize) -> bool {
        match (self.of[i], self.of[j]) {
            (Some(a), Some(b)) => a == b && self.self_equal[a],
            _ => false,
        }
    }
}

/// `v` as a number on a numeric scale: an int or a float, not a bool, and finite
fn number(v: &Bound<PyAny>) -> PyResult<Option<f64>> {
    if v.is_instance_of::<PyBool>()
        || !(v.is_instance_of::<PyInt>() || v.is_instance_of::<PyFloat>())
    {
        return Ok(None);
    }
    let x: f64 = v.extract()?;
    Ok(x.is_finite().then_some(x))
}

fn numbers(py: Python<'_>, values: &Values) -> PyResult<Vec<Option<f64>>> {
    values
        .iter()
        .map(|v| match v {
            Some(v) => number(v.bind(py)),
            None => Ok(None),
        })
        .collect()
}

/// `values` as numbers on a numeric scale (see `number()`), or should every one of them be a
/// datetime, every one a date or every one a timedelta, as the numbers that `moment()` makes of
/// them, with the name of their kind
fn scale_numbers(
    py: Python<'_>,
    values: &Values,
) -> PyResult<(Vec<Option<f64>>, Option<&'static str>)> {
    let nums = numbers(py, values)?;
    if values
        .iter()
        .zip(&nums)
        .any(|(v, n)| v.is_some() && n.is_some())
    {
        return Ok((nums, None));
    }
    let mut kind = None;
    let mut times = Vec::with_capacity(values.len());
    for v in values {
        let Some(v) = v else {
            times.push(None);
            continue;
        };
        match moment(v.bind(py))? {
            Some((k, x)) if kind.is_none_or(|kind| kind == k) => {
                kind = Some(k);
                times.push(Some(x));
            }
            _ => return Ok((nums, None)),
        }
    }
    Ok(match kind {
        Some(_) => (times, kind),
        None => (nums, None),
    })
}

/// The values at the least and the most of `nums`, which label a scale of times
fn end_values(
    py: Python<'_>,
    values: &Values,
    nums: &[Option<f64>],
) -> Option<(PyObject, PyObject)> {
    let (mut lo, mut hi): (Option<(f64, usize)>, Option<(f64, usize)>) = (None, None);
    for (i, n) in nums.iter().enumerate() {
        let Some(x) = *n else { continue };
        if lo.is_none_or(|(least, _)| x < least) {
            lo = Some((x, i));
        }
        if hi.is_none_or(|(most, _)| x > most) {
            hi = Some((x, i));
        }
    }
    let ((_, a), (_, b)) = (lo?, hi?);
    Some((
        values[a].as_ref()?.clone_ref(py),
        values[b].as_ref()?.clone_ref(py),
    ))
}

/// The scale for mapping `values` to colors: `forced` if given (by the argument `option`),
/// else sequential for times (of a `kind`) and for numbers among which there is a fraction (a
/// float), and categorical for anything else
fn pick_scale(
    py: Python<'_>,
    values: &Values,
    nums: &[Option<f64>],
    kind: Option<&str>,
    forced: Option<&str>,
    option: &str,
    param: &str,
) -> PyResult<String> {
    let mut present = values.iter().zip(nums).filter(|(v, _)| v.is_some());
    if let Some(scale) = forced {
        if scale != "categorical" && present.any(|(_, n)| n.is_none()) {
            return Err(PyValueError::new_err(format!(
                "{option}='{scale}' needs numeric values of {param}"
            )));
        }
        if scale == "diverging" && kind.is_some() {
            return Err(PyValueError::new_err(format!(
                "{option}='diverging' needs numbers, and {param} holds times; use 'sequential'"
            )));
        }
        return Ok(scale.to_string());
    }
    if kind.is_some() {
        return Ok("sequential".into());
    }
    let mut any = false;
    let mut fraction = false;
    for (v, n) in present {
        if n.is_none() {
            return Ok("categorical".into());
        }
        any = true;
        fraction |= v
            .as_ref()
            .is_some_and(|v| v.bind(py).is_instance_of::<PyFloat>());
    }
    Ok(if any && fraction {
        "sequential"
    } else {
        "categorical"
    }
    .into())
}

/// The colors that the values of `groups` are, as hex, should every one be a string that reads
/// as a CSS color, as those `Graph.colorize_node_attrs()` stores are, or else None
fn stored_colors(py: Python<'_>, groups: &Groups) -> Option<Vec<String>> {
    if groups.firsts.is_empty() {
        return None;
    }
    groups
        .firsts
        .iter()
        .map(|v| {
            let s = v.bind(py).downcast::<PyString>().ok()?.to_str().ok()?;
            css::parse(s).ok().map(css::hex)
        })
        .collect()
}

/// Python's `float(v)`
fn py_float(v: &Bound<PyAny>) -> PyResult<f64> {
    v.py().get_type::<PyFloat>().call1((v,))?.extract()
}

/// What a swatch of the legend stands for, which the viewer's legend can hide: the nodes of a
/// group of `color_by=` (None for those without a value), the edges of a group of an edge
/// attribute's, the edges within a group of a node attribute's, or those between groups
#[derive(Clone, Copy)]
enum Key {
    Nodes(Option<usize>),
    Edges(usize),
    Within(usize),
    Cross,
}

impl Key {
    /// Whether it stands for a group, rather than for the nodes without a value or the edges
    /// between groups
    fn is_group(&self) -> bool {
        !matches!(self, Key::Nodes(None) | Key::Cross)
    }
}

/// `n` with commas between its thousands
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (k, c) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A block of the legend
enum Block {
    /// `(shape, color, text, key, value)` items, the value being the group's (None for none,
    /// and for the edges between groups)
    Swatches {
        title: PyObject,
        items: Vec<(&'static str, usize, PyObject, Key, PyObject)>,
    },
    /// A numeric scale, labelled with the values its `ends` (low, high, midpoint) stand for,
    /// or for a scale of times, with the times at its ends (low, high)
    Ramp {
        title: PyObject,
        scale: String,
        ends: (f64, f64, Option<f64>),
        missing: Option<bool>,
        labels: Option<(PyObject, PyObject)>,
    },
}

/// How the edges are colored
enum EdgeColors {
    /// By color_by='s groups, an edge within one taking its color
    Plain,
    /// By an edge attribute: each edge's color, or None for none
    Each(Vec<Option<usize>>),
    /// By the groups of the ends' values of a node attribute, an edge between groups taking
    /// `cross`
    Groups {
        groups: Groups,
        colors: Vec<usize>,
        cross: usize,
    },
    /// As the node at an end is colored: its target if true, else its source
    End(bool),
}

/// The encodings, from `encode()`
struct Encoded {
    pairs: Pairs,
    node_color: Vec<usize>,
    node_groups: Option<Groups>,
    edge_colors: EdgeColors,
    // The groups of an edge attribute that `edge_color_by=` takes as groups
    edge_groups: Option<Groups>,
    widths: Vec<f64>,
    opacity: f64,
    // Each edge's opacity, from `edge_opacity_by=`
    opacities: Option<Vec<f64>>,
    radii: Vec<f64>,
    node_size: f64,
    edge_width: f64,
    // What the legend's swatches stand for, in the order it draws them, then the groups past
    // those it lists, and for each, its block's title, whether it stands for nodes or edges,
    // and its value
    keys: Vec<Key>,
    entries: Vec<(PyObject, &'static str, PyObject)>,
    // With a summary's members that `color_by=` colors, each one's color and group
    member_color: Option<Vec<usize>>,
    member_groups: Option<Vec<Option<usize>>>,
}

/// The members of a summary that opens (the nodes of its `BlockTree`, in the tree's order),
/// which its levels draw: each one's attributes, and its value of `color_by=` where some member
/// has that attribute
struct Opened {
    attrs: Vec<Option<Py<PyDict>>>,
    color_values: Option<Values>,
}

/// How the edges are colored by `edge_color_by=`
enum EdgeColorBy {
    Off,
    /// By an edge attribute (or the weights)
    Edges(Values),
    /// By a node attribute
    Nodes(Values),
    /// As the node at an end is colored, for `"target"` (true) or `"source"`
    End(bool),
}

/// What `plot()` draws of a graph, read from it once: the nodes and edges, and the values of
/// the attributes that the arguments name. `encode()` maps the values to colors and sizes, and
/// `highlight()` takes what `highlight=` picks out; `scene()` then makes the `Scene` at the
/// layout's positions.
#[pyclass(module = "edgecase._core")]
pub struct SceneBuilder {
    colors: SceneColors,
    directed: bool,
    ids: Vec<u64>,
    // Each node's degree, its in- and out-degree together in a directed graph
    degrees: Vec<usize>,
    names: Vec<String>,
    index: FxHashMap<u64, usize>,
    node_labels: Vec<Option<String>>,
    node_attrs: Vec<Option<Py<PyDict>>>,
    // The text drawn under each node
    labels: Vec<String>,
    // The edges' ends as node indexes, their IDs (None for an edge drawn without its object),
    // their ends as stored, weights and attributes
    src: Vec<usize>,
    tgt: Vec<usize>,
    edge_ids: Vec<Option<u64>>,
    tip_ends: Vec<(usize, usize)>,
    weights: Vec<Option<f64>>,
    edge_attrs: Vec<Option<Py<PyDict>>>,
    color_by: Option<PyObject>,
    color_values: Values,
    // Whether the nodes have `color_by=`'s values, as they do but where a summary's members
    // alone have the attribute
    color_own: bool,
    members: Option<Opened>,
    size_values: Option<Values>,
    edge_color_by: Option<PyObject>,
    edge_color: EdgeColorBy,
    edge_width_values: Option<Values>,
    edge_opacity_values: Option<Values>,
    edge_labels: Option<Vec<Option<String>>>,
    enc: Option<Encoded>,
    // The highlight level of each node and edge: 0 muted, 1 soft, 2 accent
    levels: Option<(Vec<u8>, Vec<u8>)>,
    // What the tooltips of nodes and edges, by ID, show over their attributes (see `tip_over()`)
    node_tip_over: FxHashMap<u64, Py<PyDict>>,
    edge_tip_over: FxHashMap<u64, Py<PyDict>>,
}

/// The border of a node of color `c`, the color darkened, made once for each color
fn darker(pairs: &mut Pairs, made: &mut FxHashMap<usize, usize>, c: usize) -> PyResult<usize> {
    if let Some(&dk) = made.get(&c) {
        return Ok(dk);
    }
    let (l, d) = pairs.list[c].clone();
    let dk = pairs.id((darken(&l, 0.3)?, darken(&d, 0.3)?));
    made.insert(c, dk);
    Ok(dk)
}

fn non_empty(py: Python<'_>, attrs: Option<&Py<PyDict>>) -> Option<Py<PyDict>> {
    attrs
        .filter(|a| !a.bind(py).is_empty())
        .map(|a| a.clone_ref(py))
}

/// The numeric attributes in `attrs` (each node's or edge's), in the order they first appear,
/// as filters for the viewer: those whose values are all ints or floats (not bools), and that
/// have two values or more. A value that isn't finite, or None, counts as none
fn numeric_attrs(
    py: Python<'_>,
    attrs: &[Option<Py<PyDict>>],
    edges: bool,
) -> PyResult<Vec<Filter>> {
    // Each name's place among them, and whether its values are numbers so far
    let mut place: FxHashMap<String, usize> = FxHashMap::default();
    let mut found: Vec<(Filter, bool)> = Vec::new();
    for (i, a) in attrs.iter().enumerate() {
        let Some(a) = a else { continue };
        for (key, v) in a.bind(py).iter() {
            let Ok(key) = key.downcast::<PyString>() else {
                continue;
            };
            let name = key.to_str()?;
            let p = match place.get(name) {
                Some(&p) => p,
                None => {
                    place.insert(name.to_string(), found.len());
                    let values = vec![f64::NAN; attrs.len()];
                    found.push((filter(name.to_string(), edges, values), true));
                    found.len() - 1
                }
            };
            let (f, numeric) = &mut found[p];
            if !*numeric || v.is_none() {
                continue;
            }
            if v.is_instance_of::<PyBool>() {
                *numeric = false;
            } else if v.is_instance_of::<PyInt>() {
                // An int too large for a float isn't one to filter by
                match v.extract::<f64>() {
                    Ok(x) => f.values[i] = x,
                    Err(_) => *numeric = false,
                }
            } else if v.is_instance_of::<PyFloat>() {
                f.integer = false;
                let x: f64 = v.extract()?;
                if x.is_finite() {
                    f.values[i] = x;
                }
            } else {
                *numeric = false;
            }
            if !*numeric {
                f.values = Vec::new();
            }
        }
    }
    Ok(found
        .into_iter()
        .filter(|(_, numeric)| *numeric)
        .filter_map(|(f, _)| ranged(f))
        .collect())
}

fn filter(name: String, edges: bool, values: Vec<f64>) -> Filter {
    Filter {
        name,
        edges,
        min: 0.0,
        max: 0.0,
        integer: true,
        values,
    }
}

/// Each member's value (of `attrs`) of the attribute `key`, or None if none has a value
fn member_values(
    py: Python<'_>,
    attrs: &[Option<Py<PyDict>>],
    key: &Bound<PyAny>,
) -> PyResult<Option<Values>> {
    let mut found = false;
    let mut values = Vec::with_capacity(attrs.len());
    for a in attrs {
        let v = match a {
            Some(a) => a.bind(py).get_item(key)?.filter(|v| !v.is_none()),
            None => None,
        };
        found |= v.is_some();
        values.push(v.map(Bound::unbind));
    }
    Ok(found.then_some(values))
}

/// `f` with the least and the most of its values, if they differ
fn ranged(mut f: Filter) -> Option<Filter> {
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f.values.iter().filter(|v| !v.is_nan()) {
        min = min.min(v);
        max = max.max(v);
    }
    (min < max).then(|| {
        (f.min, f.max) = (min, max);
        f
    })
}

fn truthy(key: &Option<Bound<PyAny>>) -> PyResult<bool> {
    match key {
        Some(k) => k.is_truthy(),
        None => Ok(false),
    }
}

/// The bows of parallel and reciprocal edges, fanned out to either side, and the sizes of
/// self-loops, each one at a node larger than the last
fn fans(names: &[String], src: &[usize], tgt: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let m = src.len();
    let mut groups: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
    let mut keys = Vec::new();
    for i in 0..m {
        let (a, b) = (src[i], tgt[i]);
        let key = if a == b || names[a] <= names[b] {
            (a, b)
        } else {
            (b, a)
        };
        groups
            .entry(key)
            .or_insert_with(|| {
                keys.push(key);
                Vec::new()
            })
            .push(i);
    }
    let mut bows = vec![0.0; m];
    let mut loop_sizes = vec![1.0; m];
    for key in keys {
        let group = &groups[&key];
        if key.0 == key.1 {
            for (k, &i) in group.iter().enumerate() {
                loop_sizes[i] = 1.0 + k as f64 * 0.6;
            }
            continue;
        }
        let n = group.len();
        if n == 1 {
            continue;
        }
        let mut step = 0.2;
        if step * (n - 1) as f64 > 1.0 {
            step = 1.0 / (n - 1) as f64;
        }
        for (k, &i) in group.iter().enumerate() {
            let offset = (k as f64 - (n - 1) as f64 / 2.0) * step;
            bows[i] = if names[src[i]] <= names[tgt[i]] {
                offset
            } else {
                -offset
            };
        }
    }
    (bows, loop_sizes)
}

impl SceneBuilder {
    /// Each node's value for `label_by=`, `size_by=` or `color_by=` `key`: the ID for `"id"`, a
    /// stored attribute of that name, or else the label (falling back to the ID) for
    /// `"label"` and the degree for `"degree"`
    fn node_values(
        &self,
        py: Python<'_>,
        key: Option<&Bound<PyAny>>,
        param: &str,
    ) -> PyResult<Values> {
        let n = self.ids.len();
        let Some(key) = key else {
            return Ok((0..n).map(|_| None).collect());
        };
        if key.eq("id")? {
            return Ok(self
                .names
                .iter()
                .map(|s| Some(PyString::new(py, s).into_any().unbind()))
                .collect());
        }
        if self.node_has(py, key)? {
            return self
                .node_attrs
                .iter()
                .map(|a| match a {
                    Some(a) => Ok(a
                        .bind(py)
                        .get_item(key)?
                        .filter(|v| !v.is_none())
                        .map(Bound::unbind)),
                    None => Ok(None),
                })
                .collect();
        }
        if key.eq("label")? {
            return Ok((0..n)
                .map(|k| {
                    let text = self.node_labels[k].as_deref().unwrap_or(&self.names[k]);
                    Some(PyString::new(py, text).into_any().unbind())
                })
                .collect());
        }
        if key.eq("degree")? {
            return self
                .degrees
                .iter()
                .map(|&degree| Ok(Some(degree.into_pyobject(py)?.into_any().unbind())))
                .collect();
        }
        let key = key.repr()?;
        let (has, options) = if param == "edge_color_by" {
            (
                "no edge or node has",
                "'id', 'label', 'degree', 'source' and 'target'",
            )
        } else {
            ("no node has", "'id', 'label' and 'degree'")
        };
        Err(PyValueError::new_err(format!(
            "{param}={key}: {has} an attribute {key} (built-in options are {options})"
        )))
    }

    /// Whether some node has a stored attribute `key`
    fn node_has(&self, py: Python<'_>, key: &Bound<PyAny>) -> PyResult<bool> {
        for attrs in self.node_attrs.iter().flatten() {
            if attrs.bind(py).contains(key)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Each edge's value of the edge attribute `key` (or its weight, for `"weight"`), or None
    /// if no edge has the attribute
    fn edge_values(&self, py: Python<'_>, key: &Bound<PyAny>) -> PyResult<Option<Values>> {
        let mut has = false;
        for attrs in self.edge_attrs.iter().flatten() {
            if attrs.bind(py).contains(key)? {
                has = true;
                break;
            }
        }
        if has {
            return self
                .edge_attrs
                .iter()
                .map(|a| match a {
                    Some(a) => Ok(a
                        .bind(py)
                        .get_item(key)?
                        .filter(|v| !v.is_none())
                        .map(Bound::unbind)),
                    None => Ok(None),
                })
                .collect::<PyResult<_>>()
                .map(Some);
        }
        if key.eq("weight")? && self.weights.iter().any(Option::is_some) {
            return Ok(Some(
                self.weights
                    .iter()
                    .map(|w| w.map(|w| PyFloat::new(py, w).into_any().unbind()))
                    .collect(),
            ));
        }
        Ok(None)
    }

    /// The edges, found from each node's neighbors, a pair of nodes once (either way round in
    /// an undirected graph), with all the edges that join them
    fn read_edges(&mut self, py: Python<'_>, graph: &Graph) {
        let mut seen: FxHashSet<(u64, u64)> = FxHashSet::default();
        for i in 0..self.ids.len() {
            let nid = self.ids[i];
            let Ok(neighbors) = graph.neighbors(nid) else {
                continue;
            };
            for nb in neighbors {
                let pair = if self.directed || nid <= nb {
                    (nid, nb)
                } else {
                    (nb, nid)
                };
                if !seen.insert(pair) {
                    continue;
                }
                let Some(&j) = self.index.get(&nb) else {
                    continue;
                };
                let eids = graph.find_edge_ids(nid, nb);
                if eids.is_empty() {
                    self.push_edge(i, j, None, (i, j), None, None);
                }
                for eid in eids {
                    let edge = graph.edge_by_id(eid);
                    let ends = edge.and_then(|e| {
                        Some((*self.index.get(&e.source)?, *self.index.get(&e.target)?))
                    });
                    match (edge, ends) {
                        (Some(e), Some(ends)) => {
                            let attrs = non_empty(py, e.attributes.as_ref());
                            self.push_edge(i, j, Some(eid), ends, e.weight, attrs);
                        }
                        _ => self.push_edge(i, j, Some(eid), (i, j), None, None),
                    }
                }
            }
        }
    }

    /// Which of the legend's swatches (`keys`, as it draws them) each node and edge falls under:
    /// 0 for none, else the swatch's place plus 1
    fn legend_keys(&self, keys: &[Key]) -> (Vec<u32>, Vec<u32>) {
        let enc = self.enc.as_ref().expect("encoded");
        // The place of each group's swatch, the first that stands for it: the nodes', the edges'
        // own, those within a group of the ends', and those between groups
        let (mut nodes, mut edges, mut within) = (
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        );
        let mut cross = 0;
        for (place, key) in keys.iter().enumerate() {
            let place = place as u32 + 1;
            match *key {
                Key::Nodes(g) => {
                    nodes.entry(g).or_insert(place);
                }
                Key::Edges(g) => {
                    edges.entry(g).or_insert(place);
                }
                Key::Within(g) => {
                    within.entry(g).or_insert(place);
                }
                Key::Cross => {
                    if cross == 0 {
                        cross = place;
                    }
                }
            }
        }
        let mut node_key = vec![0u32; self.ids.len()];
        let mut edge_key = vec![0u32; self.src.len()];
        if let Some(groups) = &enc.node_groups {
            for (k, of) in groups.of.iter().enumerate() {
                node_key[k] = nodes.get(of).copied().unwrap_or(0);
            }
        }
        match &enc.edge_colors {
            // An edge colored as an end is of that end's group
            EdgeColors::End(target) => {
                for (i, &(s, t)) in self.tip_ends.iter().enumerate() {
                    edge_key[i] = node_key[if *target { t } else { s }];
                }
            }
            EdgeColors::Each(_) => {
                if let Some(groups) = &enc.edge_groups {
                    for (i, of) in groups.of.iter().enumerate() {
                        edge_key[i] = of.and_then(|g| edges.get(&g).copied()).unwrap_or(0);
                    }
                }
            }
            EdgeColors::Groups { groups, .. } => {
                for i in 0..self.src.len() {
                    let (a, b) = (self.src[i], self.tgt[i]);
                    edge_key[i] = if groups.same(a, b) {
                        groups.of[a]
                            .and_then(|g| within.get(&g).copied())
                            .unwrap_or(0)
                    } else if groups.of[a].is_some() || groups.of[b].is_some() {
                        cross
                    } else {
                        0
                    };
                }
            }
            EdgeColors::Plain => {}
        }
        (node_key, edge_key)
    }

    /// Which of the legend's swatches each of a summary's members falls under, as
    /// `legend_keys()` has the nodes', where `color_by=` colors them by groups
    fn member_keys(&self, keys: &[Key]) -> Option<Vec<u32>> {
        let groups = self.enc.as_ref()?.member_groups.as_ref()?;
        let mut places = FxHashMap::default();
        for (place, key) in keys.iter().enumerate() {
            if let Key::Nodes(g) = *key {
                places.entry(g).or_insert(place as u32 + 1);
            }
        }
        Some(
            groups
                .iter()
                .map(|g| places.get(g).copied().unwrap_or(0))
                .collect(),
        )
    }

    /// The numeric attributes that the viewer's filters and `filters=` filter by, with the
    /// nodes' degree unless an attribute has its name, as `color_by=` takes it, and the edges'
    /// weight likewise
    fn filter_columns(&self, py: Python<'_>) -> PyResult<Vec<Filter>> {
        let mut filters = Vec::new();
        let has = |attrs: &[Option<Py<PyDict>>], key: &str| -> PyResult<bool> {
            for a in attrs.iter().flatten() {
                if a.bind(py).contains(key)? {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        if !has(&self.node_attrs, "degree")? {
            let values = self.degrees.iter().map(|&d| d as f64).collect();
            filters.extend(ranged(filter("degree".into(), false, values)));
        }
        filters.extend(numeric_attrs(py, &self.node_attrs, false)?);
        if !has(&self.edge_attrs, "weight")? {
            let values = self.weights.iter().map(|w| w.unwrap_or(f64::NAN)).collect();
            // The weights are floats, whatever they were given as, so whole ones are ints
            let mut weight = filter("weight".into(), true, values);
            weight.integer = weight.values.iter().all(|w| w.is_nan() || w.fract() == 0.0);
            filters.extend(ranged(weight));
        }
        filters.extend(numeric_attrs(py, &self.edge_attrs, true)?);
        Ok(filters)
    }

    fn push_edge(
        &mut self,
        src: usize,
        tgt: usize,
        id: Option<u64>,
        ends: (usize, usize),
        weight: Option<f64>,
        attrs: Option<Py<PyDict>>,
    ) {
        self.src.push(src);
        self.tgt.push(tgt);
        self.edge_ids.push(id);
        self.tip_ends.push(ends);
        self.weights.push(weight);
        self.edge_attrs.push(attrs);
    }

    /// Colors for numbers `nums` on the sequential or diverging `scale` (missing ones in
    /// `missing`), and the (low, high, midpoint) the scale's ends stand for
    fn numeric_colors(
        &self,
        pairs: &mut Pairs,
        nums: &[Option<f64>],
        scale: &str,
        midpoint: Option<&Bound<PyAny>>,
        missing: usize,
    ) -> PyResult<(Vec<usize>, (f64, f64, Option<f64>))> {
        let mut present = nums.iter().flatten().copied();
        let Some(first) = present.next() else {
            return Ok((vec![missing; nums.len()], (0.0, 0.0, None)));
        };
        let (lo, hi) = present.fold((first, first), |(lo, hi), v| (py_min(lo, v), py_max(hi, v)));
        let (stops, base, extent, ends) = if scale == "diverging" {
            let mid = match midpoint {
                Some(m) if !m.is_none() => py_float(m)?,
                _ => 0.0,
            };
            let mut extent = py_max((hi - mid).abs(), (mid - lo).abs());
            if extent == 0.0 {
                extent = 1.0;
            }
            let ends = (mid - extent, mid + extent, Some(mid));
            (&self.colors.diverging, mid, extent, ends)
        } else {
            let mut span = hi - lo;
            if span == 0.0 {
                span = 1.0;
            }
            (&self.colors.sequential, lo, span, (lo, hi, None))
        };
        let mut scale = Scale::new(stops.clone());
        let mut ids: HashMap<Pair, usize> = HashMap::new();
        let mut out = Vec::with_capacity(nums.len());
        for v in nums {
            out.push(match v {
                Some(v) => {
                    let pair = scale.at((v - base) / extent)?;
                    *ids.entry(pair).or_insert_with_key(|p| pairs.id(p.clone()))
                }
                None => missing,
            });
        }
        Ok((out, ends))
    }
}

#[pymethods]
impl SceneBuilder {
    #[new]
    #[pyo3(signature = (
        graph,
        colors,
        label_by=None,
        size_by=None,
        color_by=None,
        edge_color_by=None,
        edge_width_by=None,
        edge_label_by=None,
        members=None,
        edge_opacity_by=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        graph: PyRef<'_, Graph>,
        colors: SceneColors,
        label_by: Option<Bound<'_, PyAny>>,
        size_by: Option<Bound<'_, PyAny>>,
        color_by: Option<Bound<'_, PyAny>>,
        edge_color_by: Option<Bound<'_, PyAny>>,
        edge_width_by: Option<Bound<'_, PyAny>>,
        edge_label_by: Option<Bound<'_, PyAny>>,
        members: Option<(PyRef<'_, Graph>, PyRef<'_, BlockTree>)>,
        edge_opacity_by: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ids = graph.get_node_ids();
        let names: Vec<String> = ids.iter().map(u64::to_string).collect();
        let index = ids.iter().enumerate().map(|(k, &id)| (id, k)).collect();
        let directed = graph.is_directed();
        let degrees = ids
            .iter()
            .map(|&id| {
                if directed {
                    graph.get_in_degree(id) + graph.get_out_degree(id)
                } else {
                    graph.degree_rust(id)
                }
            })
            .collect();
        let mut node_labels = Vec::with_capacity(ids.len());
        let mut node_attrs = Vec::with_capacity(ids.len());
        for &id in &ids {
            let node = graph.node_by_id(id);
            node_labels.push(node.and_then(|n| n.label.clone()));
            node_attrs.push(non_empty(py, node.and_then(|n| n.attributes.as_ref())));
        }
        let mut b = SceneBuilder {
            colors,
            directed,
            ids,
            degrees,
            names,
            index,
            node_labels,
            node_attrs,
            labels: Vec::new(),
            src: Vec::new(),
            tgt: Vec::new(),
            edge_ids: Vec::new(),
            tip_ends: Vec::new(),
            weights: Vec::new(),
            edge_attrs: Vec::new(),
            color_by: color_by.as_ref().map(|k| k.clone().unbind()),
            color_values: Vec::new(),
            color_own: true,
            members: None,
            size_values: None,
            edge_color_by: edge_color_by.as_ref().map(|k| k.clone().unbind()),
            edge_color: EdgeColorBy::Off,
            edge_width_values: None,
            edge_opacity_values: None,
            edge_labels: None,
            enc: None,
            levels: None,
            node_tip_over: FxHashMap::default(),
            edge_tip_over: FxHashMap::default(),
        };
        let label_values = b.node_values(py, label_by.as_ref(), "label_by")?;
        let size_values = b.node_values(py, size_by.as_ref(), "size_by")?;
        // A summary's members, colored by `color_by=` where some of them have the attribute,
        // on one scale with the summary's nodes where they have it too, or else alone
        if let Some((graph, tree)) = &members {
            let attrs: Vec<_> = tree
                .ids
                .iter()
                .map(|&id| non_empty(py, graph.node_by_id(id).and_then(|n| n.attributes.as_ref())))
                .collect();
            let color_values = match &color_by {
                Some(key) => member_values(py, &attrs, key)?,
                None => None,
            };
            if let (Some(key), Some(_)) = (&color_by, &color_values) {
                let builtin = key.eq("id")? || key.eq("label")? || key.eq("degree")?;
                b.color_own = builtin || b.node_has(py, key)?;
            }
            b.members = Some(Opened {
                attrs,
                color_values,
            });
        }
        b.color_values = if b.color_own {
            b.node_values(py, color_by.as_ref(), "color_by")?
        } else {
            (0..b.ids.len()).map(|_| None).collect()
        };
        let mut labels = Vec::with_capacity(b.ids.len());
        for (name, v) in b.names.iter().zip(&label_values) {
            labels.push(match v {
                Some(v) => v.bind(py).str()?.to_str()?.to_string(),
                None => name.clone(),
            });
        }
        b.labels = labels;
        if truthy(&size_by)? {
            b.size_values = Some(size_values);
        }
        b.read_edges(py, &graph);
        // edge_color_by= names an edge attribute, or else a node attribute whose groups the
        // edges take on, or, with neither of the name, an end whose color the edges take
        if let Some(key) = edge_color_by
            .as_ref()
            .filter(|k| k.is_truthy().unwrap_or(false))
        {
            b.edge_color = match b.edge_values(py, key)? {
                Some(values) => EdgeColorBy::Edges(values),
                None if !b.node_has(py, key)? && (key.eq("source")? || key.eq("target")?) => {
                    EdgeColorBy::End(key.eq("target")?)
                }
                None => EdgeColorBy::Nodes(b.node_values(py, Some(key), "edge_color_by")?),
            };
        }
        for (by, param) in [
            (&edge_width_by, "edge_width_by"),
            (&edge_opacity_by, "edge_opacity_by"),
        ] {
            let Some(key) = by.as_ref().filter(|k| k.is_truthy().unwrap_or(false)) else {
                continue;
            };
            let Some(values) = b.edge_values(py, key)? else {
                let key = key.repr()?;
                return Err(PyValueError::new_err(format!(
                    "{param}={key}: no edge has an attribute {key}"
                )));
            };
            if param == "edge_width_by" {
                b.edge_width_values = Some(values);
            } else {
                b.edge_opacity_values = Some(values);
            }
        }
        if let Some(key) = edge_label_by
            .as_ref()
            .filter(|k| k.is_truthy().unwrap_or(false))
        {
            let values = b
                .edge_values(py, key)?
                .unwrap_or_else(|| (0..b.src.len()).map(|_| None).collect());
            let mut texts = Vec::with_capacity(values.len());
            for v in values {
                texts.push(match v {
                    Some(v) => Some(v.bind(py).str()?.to_str()?.to_string()),
                    None => None,
                });
            }
            b.edge_labels = Some(texts);
        }
        Ok(b)
    }

    /// The nodes' IDs as text, in the order of the graph's node IDs
    #[getter]
    fn node_names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// The edges' ends as node IDs in text
    #[getter]
    fn edge_names(&self) -> Vec<(String, String)> {
        self.src
            .iter()
            .zip(&self.tgt)
            .map(|(&a, &b)| (self.names[a].clone(), self.names[b].clone()))
            .collect()
    }

    /// A hash of the nodes' IDs and the edges' ends, in their order here, which is all that the
    /// force layout and overlap removal read of the graph: the same until the graph changes, for
    /// `plot()` to keep its layout by
    #[getter]
    fn layout_key(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.ids.hash(&mut hasher);
        self.src.hash(&mut hasher);
        self.tgt.hash(&mut hasher);
        hasher.finish()
    }

    /// The nodes' radii, once encoded
    #[getter]
    fn radii(&self) -> PyResult<Vec<f64>> {
        match &self.enc {
            Some(enc) => Ok(enc.radii.clone()),
            None => Err(PyValueError::new_err("the radii come from encode()")),
        }
    }

    /// The legend's swatches, once encoded, in the order it draws them, as `filters=` names
    /// them: each one's block's title (the attribute), `"nodes"` or `"edges"` for what it stands
    /// for, and its group's value, None for the nodes without one and for the edges between
    /// groups
    #[getter]
    fn legend_entries(&self, py: Python<'_>) -> PyResult<Vec<(PyObject, &'static str, PyObject)>> {
        match &self.enc {
            Some(enc) => Ok(enc
                .entries
                .iter()
                .map(|(title, of, value)| (title.clone_ref(py), *of, value.clone_ref(py)))
                .collect()),
            None => Err(PyValueError::new_err(
                "the legend's entries come from encode()",
            )),
        }
    }

    /// Map the values to colors (from `palette`, or on a numeric scale), sizes and widths, and
    /// return the legend's blocks (none without `legend`). With `proportional`, as for counts,
    /// the sizes and widths are in proportion to the values from 0 (a node's area, an edge's
    /// width), the largest at the most they take, and no less than the least
    #[pyo3(signature = (
        palette,
        color_scale,
        color_midpoint,
        cross_community_color,
        node_size,
        edge_width,
        edge_opacity,
        legend,
        proportional=false,
        edge_color_scale=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn encode<'py>(
        &mut self,
        py: Python<'py>,
        palette: Vec<String>,
        color_scale: Option<String>,
        color_midpoint: Option<Bound<'py, PyAny>>,
        cross_community_color: Option<String>,
        node_size: f64,
        edge_width: f64,
        mut edge_opacity: f64,
        legend: bool,
        proportional: bool,
        edge_color_scale: Option<String>,
    ) -> PyResult<Bound<'py, PyList>> {
        let n = self.ids.len();
        let default_opacity = edge_opacity == 0.4;
        let m = self.src.len();
        let color_by_on = match &self.color_by {
            Some(k) => k.bind(py).is_truthy()?,
            None => false,
        };
        let edge_color_by_on = !matches!(self.edge_color, EdgeColorBy::Off);
        if (color_by_on || edge_color_by_on) && palette.is_empty() {
            return Err(PyValueError::new_err("the palette has no colors"));
        }
        let mut pairs = Pairs::default();
        let mut blocks: Vec<Block> = Vec::new();
        let missing = pairs.id(self.colors.missing.clone());
        let text =
            |v: &PyObject| -> PyResult<PyObject> { Ok(v.bind(py).str()?.into_any().unbind()) };
        let no_value = || PyString::new(py, "no value").into_any().unbind();
        let title =
            |k: &Option<PyObject>| k.as_ref().map_or_else(|| py.None(), |k| k.clone_ref(py));

        // The nodes' colors, and with a summary's members that `color_by=` reaches, theirs after
        // the nodes' own (where the nodes have its values), on the same scale
        let member_values = self
            .members
            .as_ref()
            .and_then(|m| m.color_values.as_ref())
            .filter(|_| color_by_on);
        let lead = if self.color_own { n } else { 0 };
        let joint: Option<Values> = member_values.map(|members| {
            self.color_values[..lead]
                .iter()
                .chain(members)
                .map(|v| v.as_ref().map(|v| v.clone_ref(py)))
                .collect()
        });
        let values = joint.as_ref().unwrap_or(&self.color_values);
        let mut node_groups = None;
        let mut member_groups = None;
        let mut node_color = if color_by_on {
            let (nums, kind) = scale_numbers(py, values)?;
            let forced = color_scale.as_deref();
            let scale = pick_scale(py, values, &nums, kind, forced, "color_scale", "color_by")?;
            if scale == "categorical" {
                // Nodes without a value are gray, as on a numeric scale, rather than taking a hue
                let mut groups = Groups::new(py, values)?;
                // Values that are all colors are drawn as they are, in either theme and with no
                // legend, unless color_scale="categorical" asks for the palette's
                let stored = match color_scale {
                    None => stored_colors(py, &groups),
                    Some(_) => None,
                };
                let colors: Vec<usize> = match stored {
                    Some(stored) => stored.iter().map(|c| pairs.same(c)).collect(),
                    None => {
                        let ranks = groups.order(py, palette.len())?;
                        let colors: Vec<usize> = ranks
                            .iter()
                            .map(|&r| pairs.same(&palette[r % palette.len()]))
                            .collect();
                        let mut items = Vec::new();
                        for g in groups.sorted(&ranks) {
                            items.push((
                                "node",
                                colors[g],
                                text(&groups.firsts[g])?,
                                Key::Nodes(Some(g)),
                                groups.firsts[g].clone_ref(py),
                            ));
                        }
                        if groups.of.iter().any(Option::is_none) {
                            items.push(("node", missing, no_value(), Key::Nodes(None), py.None()));
                        }
                        blocks.push(Block::Swatches {
                            title: title(&self.color_by),
                            items,
                        });
                        colors
                    }
                };
                let node_color = groups
                    .of
                    .iter()
                    .map(|g| g.map_or(missing, |g| colors[g]))
                    .collect();
                if joint.is_some() {
                    member_groups = Some(groups.of.split_off(lead));
                }
                node_groups = self.color_own.then_some(groups);
                node_color
            } else {
                let (colors, ends) = self.numeric_colors(
                    &mut pairs,
                    &nums,
                    &scale,
                    color_midpoint.as_ref(),
                    missing,
                )?;
                blocks.push(Block::Ramp {
                    title: title(&self.color_by),
                    scale,
                    ends,
                    missing: Some(nums.iter().any(Option::is_none)),
                    labels: kind.and_then(|_| end_values(py, values, &nums)),
                });
                colors
            }
        } else {
            vec![pairs.id(self.colors.node.clone()); n]
        };
        let member_color = joint.as_ref().map(|_| node_color.split_off(lead));
        if !self.color_own {
            node_color = vec![pairs.id(self.colors.node.clone()); n];
        }

        // The edges' colors: by an edge attribute's values, or by the groups of the ends
        let mut edge_groups = None;
        let edge_colors = match &self.edge_color {
            EdgeColorBy::Off => EdgeColors::Plain,
            // The nodes' colors, and their legend, with no block of the edges' own
            EdgeColorBy::End(target) => EdgeColors::End(*target),
            EdgeColorBy::Edges(values) => {
                let (nums, kind) = scale_numbers(py, values)?;
                let forced = edge_color_scale.as_deref();
                let scale = pick_scale(
                    py,
                    values,
                    &nums,
                    kind,
                    forced,
                    "edge_color_scale",
                    "edge_color_by",
                )?;
                if scale == "categorical" {
                    let groups = Groups::new(py, values)?;
                    // As for color_by=, unless edge_color_scale="categorical" asks for the
                    // palette's
                    let stored = match forced {
                        None => stored_colors(py, &groups),
                        Some(_) => None,
                    };
                    let colors: Vec<usize> = match stored {
                        Some(stored) => stored.iter().map(|c| pairs.same(c)).collect(),
                        None => {
                            let ranks = groups.order(py, palette.len())?;
                            let colors: Vec<usize> = ranks
                                .iter()
                                .map(|&r| pairs.same(&palette[r % palette.len()]))
                                .collect();
                            let mut items = Vec::new();
                            for g in groups.sorted(&ranks) {
                                let (key, value) = (Key::Edges(g), &groups.firsts[g]);
                                items.push((
                                    "edge",
                                    colors[g],
                                    text(value)?,
                                    key,
                                    value.clone_ref(py),
                                ));
                            }
                            blocks.push(Block::Swatches {
                                title: title(&self.edge_color_by),
                                items,
                            });
                            colors
                        }
                    };
                    let each = groups.of.iter().map(|g| g.map(|g| colors[g])).collect();
                    edge_groups = Some(groups);
                    EdgeColors::Each(each)
                } else {
                    let (colors, ends) = self.numeric_colors(
                        &mut pairs,
                        &nums,
                        &scale,
                        color_midpoint.as_ref(),
                        missing,
                    )?;
                    blocks.push(Block::Ramp {
                        title: title(&self.edge_color_by),
                        scale,
                        ends,
                        missing: None,
                        labels: kind.and_then(|_| end_values(py, values, &nums)),
                    });
                    // A color scale reads poorly through the default, faint edges
                    if edge_opacity == 0.4 {
                        edge_opacity = 0.85;
                    }
                    EdgeColors::Each(
                        colors
                            .into_iter()
                            .zip(&nums)
                            .map(|(c, v)| v.map(|_| c))
                            .collect(),
                    )
                }
            }
            EdgeColorBy::Nodes(values) => {
                let groups = Groups::new(py, values)?;
                let ranks = groups.order(py, palette.len())?;
                let stored = stored_colors(py, &groups);
                let colors: Vec<usize> = match &stored {
                    Some(stored) => stored.iter().map(|c| pairs.same(c)).collect(),
                    None => ranks
                        .iter()
                        .map(|&r| pairs.same(&palette[r % palette.len()]))
                        .collect(),
                };
                let cross = match cross_community_color.as_deref().filter(|c| !c.is_empty()) {
                    Some(c) => pairs.same(c),
                    None => pairs.id(self.colors.cross.clone()),
                };
                let cross_item = || {
                    (
                        "edge",
                        cross,
                        PyString::new(py, "between groups").into_any().unbind(),
                        Key::Cross,
                        py.None(),
                    )
                };
                let same_key = match (&self.edge_color_by, &self.color_by) {
                    (Some(a), Some(b)) => a.bind(py).eq(b.bind(py))?,
                    _ => false,
                };
                match blocks.first_mut() {
                    _ if stored.is_some() => {}
                    Some(Block::Swatches { items, .. }) if same_key => items.push(cross_item()),
                    _ => {
                        let mut items = Vec::new();
                        for g in groups.sorted(&ranks) {
                            items.push((
                                "edge",
                                colors[g],
                                text(&groups.firsts[g])?,
                                Key::Within(g),
                                groups.firsts[g].clone_ref(py),
                            ));
                        }
                        items.push(cross_item());
                        blocks.push(Block::Swatches {
                            title: title(&self.edge_color_by),
                            items,
                        });
                    }
                }
                EdgeColors::Groups {
                    groups,
                    colors,
                    cross,
                }
            }
        };

        // Edge widths from edge_width_by=, from half to two and a half times the base width
        let mut widths = vec![edge_width; m];
        if let Some(values) = &self.edge_width_values {
            let nums = numbers(py, values)?;
            let mut present = nums.iter().flatten().copied();
            if let Some(first) = present.next() {
                let (lo, hi) =
                    present.fold((first, first), |(lo, hi), v| (py_min(lo, v), py_max(hi, v)));
                let mut span = hi - lo;
                if span == 0.0 {
                    span = 1.0;
                }
                for (w, v) in widths.iter_mut().zip(&nums) {
                    if let Some(v) = v {
                        *w = if proportional {
                            edge_width * py_max(0.5, 2.5 * v / py_max(hi, f64::MIN_POSITIVE))
                        } else {
                            edge_width * (0.5 + 2.0 * (v - lo) / span)
                        };
                    }
                }
            }
        }

        // Edge opacities from edge_opacity_by=, from `OPACITY_LEAST` of the base opacity to the
        // base, which faint edges would read poorly under: 1, unless edge_opacity= is given
        let mut opacities = None;
        if let Some(values) = &self.edge_opacity_values {
            if default_opacity {
                edge_opacity = 1.0;
            }
            let (nums, _) = scale_numbers(py, values)?;
            let mut present = nums.iter().flatten().copied();
            let (lo, hi) = match present.next() {
                Some(first) => {
                    present.fold((first, first), |(lo, hi), v| (py_min(lo, v), py_max(hi, v)))
                }
                None => (0.0, 0.0),
            };
            opacities = Some(
                nums.iter()
                    .map(|v| match v {
                        Some(v) if hi > lo => {
                            let share =
                                OPACITY_LEAST + (1.0 - OPACITY_LEAST) * (v - lo) / (hi - lo);
                            (edge_opacity * share * 1000.0).round() / 1000.0
                        }
                        _ => edge_opacity,
                    })
                    .collect::<Vec<f64>>(),
            );
        }

        // Node sizes from size_by=, from half to twice the base size
        let mut radii = vec![node_size; n];
        if let Some(values) = &self.size_values {
            let mut sizes = Vec::with_capacity(n);
            for v in values {
                sizes.push(match v {
                    Some(v) => match py_float(v.bind(py)) {
                        Ok(x) => Some(x),
                        Err(e)
                            if e.is_instance_of::<PyTypeError>(py)
                                || e.is_instance_of::<PyValueError>(py) =>
                        {
                            None
                        }
                        Err(e) => return Err(e),
                    },
                    // float(None) is a TypeError
                    None => None,
                });
            }
            let mut valid = sizes.iter().flatten().copied();
            if let Some(first) = valid.next() {
                let (lo, hi) =
                    valid.fold((first, first), |(lo, hi), v| (py_min(lo, v), py_max(hi, v)));
                let range = if hi != lo { hi - lo } else { 1.0 };
                for (r, v) in radii.iter_mut().zip(&sizes) {
                    if let Some(v) = v {
                        *r = if proportional {
                            let share = py_max(*v, 0.0) / py_max(hi, f64::MIN_POSITIVE);
                            node_size * py_max(0.5, 2.0 * share.sqrt())
                        } else {
                            node_size * (0.5 + (v - lo) / range * 1.5)
                        };
                    }
                }
            }
        }

        // Legends list what they can tell apart: a palette's colors repeat after its length, so
        // a categorical block lists as many groups as the palette has colors (and `LEGEND_MAX`
        // at most), the largest where there are more (see `Groups::order()`), and then how many
        // more there are. Those past it have places too, after all the swatches, as its "rest",
        // so that the viewer's legend and `filters=` can hide them
        let out = PyList::empty(py);
        let (mut keys, mut entries) = (Vec::new(), Vec::new());
        let mut rests = Vec::new();
        if legend {
            let n_colors = if color_by_on || edge_color_by_on {
                palette.len()
            } else {
                0
            };
            let room = n_colors.min(LEGEND_MAX);
            for block in &blocks {
                let dict = PyDict::new(py);
                match block {
                    Block::Swatches { title, items } => {
                        dict.set_item("title", title)?;
                        dict.set_item("kind", "swatches")?;
                        let groups = items.iter().filter(|item| item.3.is_group()).count();
                        let more = groups.saturating_sub(room);
                        let more_line = || {
                            PyTuple::new(
                                py,
                                [
                                    PyString::new(py, "more").into_any(),
                                    py.None().into_bound(py),
                                    PyString::new(py, &format!("and {} more", thousands(more)))
                                        .into_any(),
                                ],
                            )
                        };
                        let list = PyList::empty(py);
                        let (mut seen, mut rest, mut said) = (0, Vec::new(), more == 0);
                        for item in items {
                            let (shape, color, text, key, value) = item;
                            if key.is_group() {
                                seen += 1;
                                if seen > room {
                                    rest.push(item);
                                    continue;
                                }
                            } else if !said {
                                // How many more, after the groups and before the nodes without
                                // a value or the edges between groups
                                list.append(more_line()?)?;
                                said = true;
                            }
                            keys.push(*key);
                            let of = if *shape == "node" { "nodes" } else { "edges" };
                            entries.push((title.clone_ref(py), of, value.clone_ref(py)));
                            let pair = &pairs.list[*color];
                            list.append(PyTuple::new(
                                py,
                                [
                                    PyString::new(py, shape).into_any(),
                                    (pair.0.as_str(), pair.1.as_str())
                                        .into_pyobject(py)?
                                        .into_any(),
                                    text.bind(py).clone(),
                                ],
                            )?)?;
                        }
                        if !said {
                            list.append(more_line()?)?;
                        }
                        if more > 0 {
                            rests.push((dict.clone(), title, rest));
                        }
                        dict.set_item("items", list)?;
                    }
                    Block::Ramp {
                        title,
                        scale,
                        ends,
                        missing,
                        labels,
                    } => {
                        dict.set_item("title", title)?;
                        dict.set_item("kind", "ramp")?;
                        dict.set_item("scale", scale)?;
                        dict.set_item("ends", *ends)?;
                        if let Some(missing) = missing {
                            dict.set_item("missing", missing)?;
                        }
                        if let Some((lo, hi)) = labels {
                            dict.set_item("labels", (lo, hi))?;
                        }
                    }
                }
                out.append(dict)?;
            }
        }
        for (dict, title, rest) in rests {
            let start = keys.len();
            for (shape, _, _, key, value) in rest {
                keys.push(*key);
                let of = if *shape == "node" { "nodes" } else { "edges" };
                entries.push((title.clone_ref(py), of, value.clone_ref(py)));
            }
            dict.set_item("rest", (start, keys.len()))?;
        }

        self.enc = Some(Encoded {
            pairs,
            node_color,
            node_groups,
            edge_colors,
            edge_groups,
            widths,
            opacity: edge_opacity,
            opacities,
            radii,
            node_size,
            edge_width,
            keys,
            entries,
            member_color,
            member_groups,
        });
        Ok(out)
    }

    /// Rows for the tooltips of the nodes and edges with these IDs, and for nothing else that
    /// their attributes feed: each value in place of the attribute's own where it has the key,
    /// and after the attributes where it doesn't. The times of a temporal graph are written out
    /// this way, as text
    fn tip_over(&mut self, nodes: HashMap<u64, Py<PyDict>>, edges: HashMap<u64, Py<PyDict>>) {
        self.node_tip_over = nodes.into_iter().collect();
        self.edge_tip_over = edges.into_iter().collect();
    }

    /// Highlight what `picked` holds: `{level: (node IDs, edge IDs)}` for `"accent"` and
    /// `"soft"`, everything else being muted
    fn highlight(&mut self, picked: HashMap<String, (HashSet<u64>, HashSet<u64>)>) {
        let mut node_level = vec![0u8; self.ids.len()];
        let mut edge_level = vec![0u8; self.src.len()];
        let edge_index: FxHashMap<u64, usize> = self
            .edge_ids
            .iter()
            .enumerate()
            .filter_map(|(i, id)| id.map(|id| (id, i)))
            .collect();
        for (level, rank) in [("soft", 1), ("accent", 2)] {
            let Some((nodes, edges)) = picked.get(level) else {
                continue;
            };
            for id in nodes {
                if let Some(&k) = self.index.get(id) {
                    node_level[k] = rank;
                }
            }
            for id in edges {
                if let Some(&i) = edge_index.get(id) {
                    edge_level[i] = rank;
                }
            }
        }
        self.levels = Some((node_level, edge_level));
    }

    /// The scene, with the nodes at `positions` (`{node ID as text: (x, y)}`) in a frame of
    /// `width` by `height` pixels. `legend` holds the legend's marks, `legend_w` pixels wide, in
    /// a column at the right, or with a `legend_h`, that high, in a band along the bottom, and
    /// `route` the margin and greatest number of waypoints for routing edges around nodes,
    /// None for straight edges. With `show_labels`, at most `max_labels` labels are drawn (see
    /// `labels.rs`), or with None, every one up to `labels::ALL_MAX` nodes and otherwise
    /// `labels::AUTO_MAX`. More than `lean_min` nodes or edges make it lean, and `viewer` keeps
    /// what the viewer needs: the tooltips as tables, and what its controls change. A `frame`,
    /// (min x, min y, width, height), legend included, is the viewbox, in place of the one
    /// fitted to the nodes. `cluster`, an attribute's name, each node's group (from 1, 0 for
    /// none) and the groups' values as text, is what the viewer's cluster force pulls together,
    /// in place of the groups of a categorical `color_by=`. With `groups`, the viewer's scene has
    /// the groups that it draws as one stand-in each where they are small on screen (see
    /// `groups.rs`), under those clusters, and SVG and images are drawn with those small at the
    /// camera as their stand-ins, as the viewer draws them there (see `stands.rs`).
    ///
    /// With `space`, the home camera's yaw and pitch in degrees, the positions are (x, y, z),
    /// and the scene is drawn as that camera sees them in perspective (see `space.rs`): framed on
    /// that projection, nearer nodes larger, drawn far to near (the edges under them all), and
    /// what lies behind the target faded toward the background. `turn`, a view's (z, yaw, pitch),
    /// each None for the home camera's, goes with `camera`, whose (x, y) are then the target's.
    ///
    /// `opened`, for a summary that opens drawn as SVG or as an image, keeps what
    /// `open_levels()` opens its blocks with (see `opened.rs`): the members' colors and what the
    /// filters and the legend's swatches turned off hide of them, and in 3D, the nodes in the
    /// layout and their colors before their depth fades them
    #[pyo3(signature = (
        positions,
        width,
        height,
        curved,
        show_labels,
        legend,
        legend_w,
        route=None,
        max_labels=None,
        lean_min=2000,
        viewer=false,
        legend_h=0.0,
        camera=None,
        filters=Vec::new(),
        off=Vec::new(),
        frame=None,
        cluster=None,
        space=None,
        turn=None,
        opened=false,
        groups=Some(false),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn scene(
        &self,
        py: Python<'_>,
        positions: &Bound<'_, PyDict>,
        width: f64,
        height: f64,
        curved: bool,
        show_labels: bool,
        legend: Bound<'_, PyAny>,
        legend_w: f64,
        route: Option<(f64, Option<usize>)>,
        max_labels: Option<usize>,
        lean_min: usize,
        viewer: bool,
        legend_h: f64,
        camera: Option<(Option<f64>, Option<f64>, f64)>,
        filters: Vec<(String, Option<String>, f64, f64)>,
        off: Vec<usize>,
        frame: Option<(f64, f64, f64, f64)>,
        cluster: Option<(String, Vec<u32>, Vec<String>)>,
        space: Option<(f64, f64)>,
        turn: Option<(Option<f64>, Option<f64>, Option<f64>)>,
        opened: bool,
        groups: Option<bool>,
    ) -> PyResult<Scene> {
        let Some(enc) = &self.enc else {
            return Err(PyValueError::new_err("encode() comes before scene()"));
        };
        let n = self.ids.len();
        let m = self.src.len();

        // The positions, and the nodes in the order the layout gave them, the order the
        // viewbox takes them in
        let by_name: FxHashMap<&str, usize> = self
            .names
            .iter()
            .enumerate()
            .map(|(k, s)| (s.as_str(), k))
            .collect();
        let (mut xs, mut ys) = (vec![0.0; n], vec![0.0; n]);
        let mut zs = vec![0.0; if space.is_some() { n } else { 0 }];
        let mut placed = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for (key, p) in positions.iter() {
            let Ok(name) = key.downcast::<PyString>() else {
                continue;
            };
            let Some(&k) = by_name.get(name.to_str()?) else {
                continue;
            };
            xs[k] = p.get_item(0)?.extract()?;
            ys[k] = p.get_item(1)?.extract()?;
            if space.is_some() {
                zs[k] = p.get_item(2)?.extract()?;
            }
            if !placed[k] {
                placed[k] = true;
                order.push(k);
            }
        }
        if let Some(k) = placed.iter().position(|p| !p) {
            return Err(PyKeyError::new_err(self.names[k].clone()));
        }
        if turn.is_some() && space.is_none() {
            return Err(PyValueError::new_err(
                "a turn is of a 3D scene, with a space",
            ));
        }
        if route.is_some() && space.is_some() {
            return Err(PyValueError::new_err("a 3D scene's edges aren't routed"));
        }

        // In 3D, the nodes as the home camera sees them, each one's radius grown by its
        // perspective, and its depth toward the eye
        let space = match space {
            Some((yaw, pitch)) => {
                if !(yaw.is_finite() && pitch.is_finite()) {
                    return Err(PyValueError::new_err(format!(
                        "the space's turn is finite, not {:?}",
                        (yaw, pitch)
                    )));
                }
                let finite = |k: usize| [xs[k], ys[k], zs[k]].iter().all(|v: &f64| v.is_finite());
                if let Some(k) = (0..n).find(|&k| !finite(k)) {
                    return Err(PyValueError::new_err(format!(
                        "the position of {} isn't finite",
                        self.names[k]
                    )));
                }
                Some(Space::new(&xs, &ys, &zs, yaw, pitch))
            }
            None => None,
        };
        let at3: Vec<[f64; 3]> = if space.is_some() {
            (0..n).map(|k| [xs[k], ys[k], zs[k]]).collect()
        } else {
            Vec::new()
        };
        let mut grow = vec![1.0; n];
        let mut depth = vec![0.0; if space.is_some() { n } else { 0 }];
        let mut behind = vec![false; n];
        let see = |eye: &Eye,
                   xs: &mut [f64],
                   ys: &mut [f64],
                   grow: &mut [f64],
                   depth: &mut [f64],
                   behind: &mut [bool]| {
            for (k, &p) in at3.iter().enumerate() {
                match eye.see(p) {
                    Some(seen) => {
                        (xs[k], ys[k], grow[k], depth[k]) = (seen.x, seen.y, seen.grow, seen.depth);
                        behind[k] = false;
                    }
                    None => behind[k] = true,
                }
            }
        };
        let mut eye = None;
        if let Some(sp) = &space {
            let home = sp.home();
            see(&home, &mut xs, &mut ys, &mut grow, &mut depth, &mut behind);
            eye = Some(home);
        }
        // The radii as drawn at home
        let home_radii: Vec<f64> = enc.radii.iter().zip(&grow).map(|(r, g)| r * g).collect();

        // The legend gets a column of its own at the right, or a band along the bottom, so that
        // it never covers the drawing
        let band = py_min(legend_h, height * 0.4);
        let column = if legend_h > 0.0 {
            0.0
        } else {
            py_min(legend_w, width * 0.4)
        };
        let pick = |v: &[f64]| order.iter().map(|&k| v[k]).collect::<Vec<_>>();
        // The labels drawn, which the frame makes room for. Their font is in the frame's units,
        // as the nodes are, so which of them overlap doesn't depend on the frame
        let levels = self.levels.as_ref();
        let font_size = py_max(8.0, py_min(13.0, enc.node_size * 0.7));
        let auto_limit = labels::auto_limit(n);
        let label_limit = max_labels.or(auto_limit);
        let mut degree = vec![0usize; n];
        for (&s, &t) in self.src.iter().zip(&self.tgt) {
            degree[s] += 1;
            degree[t] += 1;
        }
        // In 3D, by the radii as drawn, so that of nodes of a size the nearer come first, and
        // none whose label a nearer node covers
        let node_level = levels.map(|(node_level, _)| node_level.as_slice());
        let mut label_order = labels::priority(node_level, &home_radii, &degree);
        let shown = if show_labels {
            let (radii, texts) = (&home_radii, &self.labels);
            let cover = space
                .is_some()
                .then(|| labels::Cover::new(texts, &xs, &ys, radii, &depth, font_size, |_| true));
            let order = &label_order;
            labels::choose(
                texts,
                &xs,
                &ys,
                radii,
                font_size,
                order,
                label_limit,
                cover.as_ref(),
            )
        } else {
            vec![false; n]
        };
        let any_shown = shown.iter().any(|&s| s);
        let chars: Option<Vec<usize>> = any_shown.then(|| {
            order
                .iter()
                .map(|&k| {
                    if shown[k] {
                        self.labels[k].chars().count()
                    } else {
                        0
                    }
                })
                .collect()
        });
        let mut viewbox = fit_viewbox(
            &pick(&xs),
            &pick(&ys),
            &pick(&home_radii),
            chars.as_deref(),
            if any_shown { 20.0 } else { 0.0 },
            30.0,
            Some((width - column, height - band)),
        );
        if let Some((x, y, w, h)) = frame {
            if !([x, y, w, h].iter().all(|v| v.is_finite()) && w > 0.0 && h > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "the frame is a finite box of a width and height more than 0, not {:?}",
                    (x, y, w, h)
                )));
            }
            viewbox = (x, y, w, h);
        } else if legend.is_truthy()? {
            // Viewbox units per pixel
            if legend_h > 0.0 {
                let unit = viewbox.2 / width;
                viewbox.3 += band * unit;
            } else {
                let unit = viewbox.3 / height;
                viewbox.2 += column * unit;
            }
        }
        let legend_w = if legend_h > 0.0 { legend_w } else { column };

        // What `filters` hide, as the viewer's filters do: each a numeric attribute's name, of
        // `"nodes"`, `"edges"` or a summary's `"members"` (None for the first of those with an
        // attribute of the name), and the range shown, in the attribute's own; and with `off`,
        // the legend's swatches turned off, by their places among them. The viewer has them as
        // its state, to hide them itself, and the members' are for the levels that open
        let opening_on = opened && !viewer && self.members.is_some();
        // SVG and images drawn with the stand-ins of the groups small at the camera, but not a
        // summary's, which open; and with `groups` None, only where they pay (see below)
        let stands = groups != Some(false) && !viewer && !opening_on;
        let columns = if viewer || !filters.is_empty() {
            self.filter_columns(py)?
        } else {
            Vec::new()
        };
        let member_filters = match &self.members {
            Some(members) if viewer || !filters.is_empty() => {
                numeric_attrs(py, &members.attrs, false)?
            }
            _ => Vec::new(),
        };
        let mut ranges: Vec<(usize, f64, f64)> = Vec::new();
        let mut member_ranges: Vec<(usize, f64, f64)> = Vec::new();
        // Each attribute once, and within its values, as the viewer takes them
        let take = |ranges: &mut Vec<(usize, f64, f64)>, k: usize, c: &Filter, lo: f64, hi: f64| {
            if ranges.iter().all(|&(j, ..)| j != k) {
                let lo = py_max(c.min, py_min(c.max, lo));
                ranges.push((k, lo, py_max(lo, py_min(c.max, hi))));
            }
        };
        for (name, of, lo, hi) in &filters {
            let find = |e: bool| columns.iter().position(|c| c.name == *name && c.edges == e);
            let member = (!matches!(of.as_deref(), Some("nodes" | "edges")))
                .then(|| member_filters.iter().position(|c| c.name == *name))
                .flatten();
            let found = match of.as_deref() {
                Some("edges") => find(true),
                Some("nodes") => find(false),
                Some(_) => None,
                None => find(false).or_else(|| find(true)),
            };
            let Some(k) = found else {
                if let Some(j) = member {
                    if opening_on {
                        take(&mut member_ranges, j, &member_filters[j], *lo, *hi);
                    }
                    continue;
                }
                let of = match of.as_deref() {
                    Some(of) => of,
                    None if self.members.is_some() => "nodes, edges or members",
                    None => "nodes or edges",
                };
                return Err(PyValueError::new_err(format!(
                    "filters: the {of} have no attribute {} with numbers (two values or more) to \
                     filter by",
                    PyString::new(py, name).repr()?
                )));
            };
            take(&mut ranges, k, &columns[k], *lo, *hi);
        }
        let keys_on = legend.is_truthy()? && !enc.keys.is_empty();
        let n_keys = if keys_on { enc.keys.len() } else { 0 };
        if let Some(k) = off.iter().find(|&&k| k >= n_keys) {
            return Err(PyValueError::new_err(format!(
                "off has the swatch {k}, past the legend's {n_keys}"
            )));
        }
        // Those that narrow, in the payload's floats, as the viewer tests them
        let narrows = |c: &Filter, lo: f64, hi: f64| lo > c.min || hi < c.max;
        ranges.retain(|&(k, lo, hi)| narrows(&columns[k], lo, hi));
        member_ranges.retain(|&(j, lo, hi)| narrows(&member_filters[j], lo, hi));
        let within_of = |c: &Filter, lo: f64, hi: f64, i: usize| {
            let v = (c.values[i] - c.min) as f32;
            v >= (lo - c.min) as f32 && v <= (hi - c.min) as f32
        };
        let within = |&(k, lo, hi): &(usize, f64, f64), i: usize| within_of(&columns[k], lo, hi, i);
        // The members hidden, as the viewer's levels hide them: by the filters of the members'
        // attributes, and with their swatches, by those turned off
        let member_keys = keys_on.then(|| self.member_keys(&enc.keys)).flatten();
        let member_hidden = match &self.members {
            Some(members)
                if opening_on
                    && (!member_ranges.is_empty() || !off.is_empty() && member_keys.is_some()) =>
            {
                let off: FxHashSet<usize> = off.iter().copied().collect();
                let is_off = |key: u32| key > 0 && off.contains(&(key as usize - 1));
                let hidden = (0..members.attrs.len()).map(|v| {
                    member_keys.as_ref().is_some_and(|keys| is_off(keys[v]))
                        || !member_ranges
                            .iter()
                            .all(|&(j, lo, hi)| within_of(&member_filters[j], lo, hi, v))
                });
                Some(hidden.collect::<Vec<bool>>())
            }
            _ => None,
        };
        let mut node_hidden = vec![false; n];
        let mut edge_hidden = vec![false; m];
        if !viewer && (!ranges.is_empty() || !off.is_empty()) {
            let (node_key, edge_key) = if off.is_empty() {
                (vec![0; n], vec![0; m])
            } else {
                self.legend_keys(&enc.keys)
            };
            let off: FxHashSet<usize> = off.iter().copied().collect();
            let is_off = |key: u32| key > 0 && off.contains(&(key as usize - 1));
            let (node_ranges, edge_ranges): (Vec<_>, Vec<_>) =
                ranges.iter().partition(|&&(k, ..)| !columns[k].edges);
            for k in 0..n {
                node_hidden[k] = is_off(node_key[k]) || !node_ranges.iter().all(|r| within(r, k));
            }
            for i in 0..m {
                edge_hidden[i] = is_off(edge_key[i])
                    || node_hidden[self.src[i]]
                    || node_hidden[self.tgt[i]]
                    || !edge_ranges.iter().all(|r| within(r, i));
            }
        }

        // Edges routed around the nodes in their way, once for each pair of ends however many
        // edges join them
        let mut routes: Vec<Option<Vec<(f64, f64)>>> = vec![None; m];
        if let Some((margin, max_waypoints)) = route {
            let mut pair_of: FxHashMap<(usize, usize), usize> = FxHashMap::default();
            let mut pairs = Vec::new();
            let mut edge_pair = Vec::with_capacity(m);
            for i in 0..m {
                let pair = (self.src[i], self.tgt[i]);
                let k = *pair_of.entry(pair).or_insert_with(|| {
                    pairs.push(pair);
                    pairs.len() - 1
                });
                edge_pair.push(k);
            }
            let found = route_edges(
                py,
                xs.clone(),
                ys.clone(),
                enc.radii.clone(),
                pairs,
                margin,
                max_waypoints,
            )?;
            // None when the routes would bend too much
            if let Some(found) = found {
                for (route, &k) in routes.iter_mut().zip(&edge_pair) {
                    route.clone_from(&found[k]);
                }
            }
        }
        let (bows, loop_sizes) = fans(&self.names, &self.src, &self.tgt);

        // At `camera`, (x, y, zoom), the scene point at the middle (None for the frame's) and
        // the zoom, the scene is drawn as the viewer draws it there, the viewbox staying as it
        // is: moved and scaled about the frame's middle, the nodes grown by the square root of
        // the zoom and the edges keeping their width. `u` is the frame's units per pixel, as the
        // viewer fits it to the canvas, and `seen` the box in sight
        let (hx, hy) = (viewbox.0 + viewbox.2 / 2.0, viewbox.1 + viewbox.3 / 2.0);
        let u = py_max(viewbox.2 / width, viewbox.3 / height);
        let seen = (
            hx - width * u / 2.0,
            hy - height * u / 2.0,
            hx + width * u / 2.0,
            hy + height * u / 2.0,
        );
        // In 3D, the camera targets its (x, y) and the turn's z, the middle's where it leaves them
        // out, and the scene is projected again as it sees it
        let (mid_x, mid_y) = space.map_or((hx, hy), |sp| (sp.center[0], sp.center[1]));
        let camera = camera
            .filter(|_| !viewer)
            .map(|(x, y, zoom)| (x.unwrap_or(mid_x), y.unwrap_or(mid_y), zoom));
        let mut radii = enc.radii.clone();
        // In 2D, the stand-ins' groups are of the nodes before the camera moves them, and the
        // stand-ins are moved as they are
        let flat_at: Vec<[f64; 3]> = if stands && space.is_none() {
            (0..n).map(|k| [xs[k], ys[k], 0.0]).collect()
        } else {
            Vec::new()
        };
        let flat = match camera {
            Some((cx, cy, zoom)) if space.is_none() => (hx, hy, cx, cy, zoom),
            _ => (hx, hy, hx, hy, 1.0),
        };
        if let (Some(sp), Some((cx, cy, zoom))) = (&space, camera) {
            let (z, yaw, pitch) = turn.unwrap_or((None, None, None));
            let target = [cx, cy, z.unwrap_or(sp.center[2])];
            let (yaw, pitch) = (yaw.unwrap_or(sp.yaw), pitch.unwrap_or(sp.pitch));
            if !(zoom.is_finite()
                && zoom > 0.0
                && target.iter().all(|v| v.is_finite())
                && yaw.is_finite()
                && pitch.is_finite())
            {
                return Err(PyValueError::new_err(format!(
                    "the camera is at a finite point and turn with a zoom more than 0, not {:?}",
                    (target, yaw, pitch, zoom)
                )));
            }
            let at = sp.eye(target, yaw, pitch, zoom);
            see(&at, &mut xs, &mut ys, &mut grow, &mut depth, &mut behind);
            eye = Some(at);
        } else if let Some((cx, cy, zoom)) = camera {
            if !(zoom.is_finite() && zoom > 0.0 && cx.is_finite() && cy.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "the camera is at a finite point with a zoom more than 0, not {:?}",
                    (cx, cy, zoom)
                )));
            }
            let at = |x: f64, y: f64| (hx + (x - cx) * zoom, hy + (y - cy) * zoom);
            for k in 0..n {
                (xs[k], ys[k]) = at(xs[k], ys[k]);
                radii[k] *= zoom.sqrt();
            }
            for route in routes.iter_mut().flatten() {
                for p in route.iter_mut() {
                    *p = at(p.0, p.1);
                }
            }
        }
        if space.is_some() {
            for (r, g) in radii.iter_mut().zip(&grow) {
                *r *= g;
            }
        }

        // The colors, as indexes into the scene's table of those it uses
        let mut pairs = enc.pairs.clone();
        let mut table = Table {
            colors: Vec::new(),
            of: Vec::new(),
        };
        let edge_default = pairs.id(self.colors.edge.clone());
        let accent = pairs.id(self.colors.accent.clone());
        let muted_node = pairs.id(self.colors.muted_node.clone());
        let muted_label = pairs.id(self.colors.muted_label.clone());
        let label = pairs.id(self.colors.label.clone());
        let edge_color_by_on = !matches!(self.edge_color, EdgeColorBy::Off);
        // The summary's nodes are colored as without `color_by=` where its members alone are
        let color_by_on = match &self.color_by {
            Some(k) => self.color_own && k.bind(py).is_truthy()?,
            None => false,
        };

        // Edges
        let mut edge_color = Vec::with_capacity(m);
        let mut edge_width = Vec::with_capacity(m);
        let mut edge_opacity = Vec::with_capacity(m);
        // For the viewer, each edge's color before highlighting changed it, and in 3D its
        // opacity before its depth faded it
        let mut edge_base = Vec::new();
        let mut unfaded_opacity = Vec::new();
        for i in 0..m {
            let (a, b) = (self.src[i], self.tgt[i]);
            let mut c = edge_default;
            match &enc.edge_colors {
                EdgeColors::Each(colors) => {
                    if let Some(own) = colors[i] {
                        c = own;
                    }
                }
                EdgeColors::Groups {
                    groups,
                    colors,
                    cross,
                } => {
                    if groups.same(a, b) {
                        c = colors[groups.of[a].expect("a node in a group")];
                    } else if groups.of[a].is_some() || groups.of[b].is_some() {
                        c = *cross;
                    }
                }
                EdgeColors::Plain => {
                    if color_by_on && enc.node_groups.as_ref().is_some_and(|g| g.same(a, b)) {
                        c = enc.node_color[a];
                    }
                }
                EdgeColors::End(target) => {
                    let (s, t) = self.tip_ends[i];
                    c = enc.node_color[if *target { t } else { s }];
                }
            }
            let mut w = enc.widths[i];
            let own_opacity = enc.opacities.as_ref().map_or(enc.opacity, |o| o[i]);
            let mut opacity = own_opacity;
            if viewer && levels.is_some() {
                edge_base.push(c);
            }
            if let Some((_, edge_level)) = levels {
                match edge_level[i] {
                    0 => {
                        c = edge_default;
                        opacity = own_opacity * 0.5;
                    }
                    level => {
                        // A highlighted edge keeps a color that edge_color_by= gives it, or
                        // else takes the accent (rather than its group's color from
                        // color_by=, so that a path or matching is all of one color)
                        if !edge_color_by_on || c == edge_default {
                            c = accent;
                        }
                        if level == 2 {
                            w = py_max(w * 2.0, 1.5);
                            opacity = py_max(own_opacity, 0.9);
                        } else {
                            w = py_max(w * 1.3, 1.0);
                            opacity = py_max(own_opacity, 0.5);
                        }
                    }
                }
            }
            // In 3D, an edge fades by the depth of its middle, in the nodes' steps, so that the
            // edges of a step share their style
            if (viewer || opening_on || stands) && eye.is_some() {
                unfaded_opacity.push(opacity);
            }
            if let Some(eye) = &eye {
                let step = eye.fade_step((depth[a] + depth[b]) / 2.0) as f64;
                opacity *= 1.0 - FADE_MAX * step / FADE_STEPS as f64;
                opacity = (opacity * 1000.0).round() / 1000.0;
            }
            edge_color.push(table.index(&pairs, c));
            edge_width.push(w);
            edge_opacity.push(opacity);
        }
        // Zoomed in, the arrowheads grow with the nodes, as the viewer's do (see `LINK_VS` in
        // `static/viewer.js`): by the square root of the zoom, up to three times, though no
        // longer than their nodes are across. In 3D they grow with the nodes they point to, by
        // the zoom and the perspective, and those of far ones shrink by their perspective
        let mut head = Vec::new();
        if self.directed && (camera.is_some() || space.is_some()) {
            let zoom = camera.map_or(1.0, |(_, _, zoom)| zoom);
            head = (0..m)
                .map(|i| {
                    let (w, t) = (edge_width[i], self.tgt[i]);
                    let base = py_max(w / 1.2, 0.6);
                    let (grown, least) = match space {
                        Some(_) => (grow[t], py_min(1.0, grow[t] / zoom.sqrt())),
                        None => (zoom.sqrt(), 1.0),
                    };
                    let zoomed = grown.min(radii[t] / (4.0 * base)).clamp(least, 3.0);
                    if zoomed != 1.0 {
                        1.2 * base * zoomed
                    } else {
                        w
                    }
                })
                .collect();
        }
        // Highlighted elements are drawn over the muted ones, and accent over soft
        let mut edge_order: Vec<usize> = (0..m).collect();
        if !depth.is_empty() {
            // In 3D, far to near within each level
            let mid = |i: usize| depth[self.src[i]] + depth[self.tgt[i]];
            edge_order.sort_by(|&i, &j| mid(i).total_cmp(&mid(j)));
        }
        if let Some((_, edge_level)) = levels {
            edge_order.sort_by_key(|&i| edge_level[i]);
        }
        // The bow of the edges that the levels add, the first edge's, as the viewer takes it
        let first_bow = edge_order.first().map_or(0.0, |&i| bows[i]);

        // Nodes
        let surface = &self.colors.surface;
        let mut softened: FxHashMap<usize, usize> = FxHashMap::default();
        let mut darkened: FxHashMap<usize, usize> = FxHashMap::default();
        // In 3D, the colors mixed toward the background, by the fade's step
        let mut faded: FxHashMap<(usize, u8), usize> = FxHashMap::default();
        let mut fade = |pairs: &mut Pairs, c: usize, step: u8| -> PyResult<usize> {
            if step == 0 {
                return Ok(c);
            }
            if let Some(&f) = faded.get(&(c, step)) {
                return Ok(f);
            }
            let t = FADE_MAX * step as f64 / FADE_STEPS as f64;
            let (l, d) = pairs.list[c].clone();
            let f = pairs.id((mix(&l, &surface.0, t)?, mix(&d, &surface.1, t)?));
            faded.insert((c, step), f);
            Ok(f)
        };
        let mut fill = Vec::with_capacity(n);
        let mut border = Vec::with_capacity(n);
        let mut border_width = Vec::with_capacity(n);
        let mut border_opacity = Vec::with_capacity(n);
        // For the viewer in 3D, the nodes' colors and border widths before their depth faded
        // and grew them, as the levels that open in 3D draw them from too, and the stand-ins
        let unseen = viewer && space.is_some();
        let plain = space.is_some() && (viewer || opening_on) || stands;
        let (mut plain_fill, mut plain_border, mut plain_width) =
            (Vec::new(), Vec::new(), Vec::new());
        for k in 0..n {
            let mut c = enc.node_color[k];
            let (mut bo, mut bw) = (0.3, 1.5);
            let mut ring = None;
            if let Some((node_level, _)) = levels {
                if !color_by_on {
                    c = accent;
                }
                match node_level[k] {
                    0 => c = muted_node,
                    1 => {
                        // A ring of the color around a pale version of it
                        ring = Some(c);
                        c = match softened.get(&c) {
                            Some(&s) => s,
                            None => {
                                let (l, d) = pairs.list[c].clone();
                                let s = pairs
                                    .id((mix(&l, &surface.0, 0.7)?, mix(&d, &surface.1, 0.7)?));
                                softened.insert(c, s);
                                s
                            }
                        };
                        (bo, bw) = (1.0, 2.0);
                    }
                    _ => {}
                }
            }
            let edge = match ring {
                Some(r) => r,
                None => darker(&mut pairs, &mut darkened, c)?,
            };
            if plain {
                plain_fill.push(c);
                plain_border.push(edge);
            }
            let step = eye.map_or(0, |eye| eye.fade_step(depth[k]));
            let (c, edge) = (fade(&mut pairs, c, step)?, fade(&mut pairs, edge, step)?);
            fill.push(table.index(&pairs, c));
            border.push(table.index(&pairs, edge));
            // Borders are at most half as wide as the nodes' radii, as the viewer's are, and grow
            // with them
            bw = py_min(bw, 0.5 * enc.radii[k]);
            if plain {
                plain_width.push(bw);
            }
            if space.is_some() {
                bw *= grow[k];
            } else if let Some((_, _, zoom)) = camera {
                bw *= zoom.sqrt();
            }
            border_width.push(bw);
            border_opacity.push(bo);
        }
        // A summary's members, as its levels draw them: their colors, where `color_by=` colors
        // them, their swatches and their numeric attributes
        let members = match &enc.member_color {
            Some(colors) if viewer || opening_on => {
                let (mut fill, mut border) = (Vec::new(), Vec::new());
                for &c in colors {
                    fill.push(table.index(&pairs, c));
                    let dk = darker(&mut pairs, &mut darkened, c)?;
                    border.push(table.index(&pairs, dk));
                }
                Some((fill, border))
            }
            _ => None,
        };
        let members = self
            .members
            .as_ref()
            .filter(|_| viewer || opening_on)
            .map(|_| Members {
                color: members,
                keys: member_keys,
                filters: if viewer { member_filters } else { Vec::new() },
            });
        let mut node_order: Vec<usize> = (0..n).collect();
        if !depth.is_empty() {
            // In 3D, far to near, whatever their highlighting
            node_order.sort_by(|&a, &b| depth[a].total_cmp(&depth[b]));
        } else if let Some((node_level, _)) = levels {
            node_order.sort_by_key(|&k| node_level[k]);
        }
        let mut label_colors = Vec::with_capacity(n);
        let mut plain_label = Vec::new();
        for k in 0..n {
            let muted = levels.is_some_and(|(node_level, _)| node_level[k] == 0);
            if plain {
                plain_label.push(if muted { muted_label } else { label });
            }
            // In 3D, faded with their nodes
            let step = eye
                .filter(|_| show_labels)
                .map_or(0, |eye| eye.fade_step(depth[k]));
            let c = fade(&mut pairs, if muted { muted_label } else { label }, step)?;
            label_colors.push(table.index(&pairs, c));
        }

        // What is hidden isn't drawn, nor at a camera is what is out of sight, and the labels are
        // chosen again from those of the nodes shown, at the camera in their size in pixels, as
        // the viewer chooses them
        let mut shown = shown;
        let mut label_font = font_size;
        let mut edge_labels = self.edge_labels.clone();
        if camera.is_some() || node_hidden.contains(&true) || edge_hidden.contains(&true) {
            let font = if camera.is_some() {
                font_size * u
            } else {
                font_size
            };
            let overlaps = |x0: f64, y0: f64, x1: f64, y1: f64| {
                x1 >= seen.0 && x0 <= seen.2 && y1 >= seen.1 && y0 <= seen.3
            };
            let in_sight = |k: usize| {
                let r = radii[k] + border_width[k];
                camera.is_none()
                    || !behind[k] && overlaps(xs[k] - r, ys[k] - r, xs[k] + r, ys[k] + r)
            };
            let edge_in_sight = |i: usize| {
                if camera.is_none() {
                    return true;
                }
                let (a, b) = (self.src[i], self.tgt[i]);
                if behind[a] || behind[b] {
                    return false;
                }
                let (mut x0, mut x1) = (py_min(xs[a], xs[b]), py_max(xs[a], xs[b]));
                let (mut y0, mut y1) = (py_min(ys[a], ys[b]), py_max(ys[a], ys[b]));
                for &(x, y) in routes[i].iter().flatten() {
                    (x0, x1, y0, y1) = (py_min(x0, x), py_max(x1, x), py_min(y0, y), py_max(y1, y));
                }
                // How far a curve or a loop can reach past its ends
                let pad = if a == b {
                    radii[a] * (1.0 + 5.0 * loop_sizes[i])
                } else {
                    let bow = if curved { 0.2 + bows[i] } else { bows[i] };
                    (xs[a] - xs[b]).hypot(ys[a] - ys[b]) * bow.abs()
                } + edge_width[i]
                    + 1.0;
                overlaps(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            };
            if show_labels {
                let masked: Vec<String> = (0..n)
                    .map(|k| {
                        let text = &self.labels[k];
                        if node_hidden[k] || behind[k] {
                            return String::new();
                        }
                        if camera.is_some() {
                            let half = text.chars().count() as f64 * font * labels::CHAR_W / 2.0;
                            let top = ys[k] + radii[k] + 2.0;
                            if !overlaps(xs[k] - half, top, xs[k] + half, top + 1.25 * font) {
                                return String::new();
                            }
                        }
                        text.clone()
                    })
                    .collect();
                // In 3D, the radii and depths are the camera's
                let cover = space.is_some().then(|| {
                    label_order = labels::priority(node_level, &radii, &degree);
                    let drawn = |k: usize| !node_hidden[k] && !behind[k];
                    labels::Cover::new(&masked, &xs, &ys, &radii, &depth, font, drawn)
                });
                let order = &label_order;
                let cover = cover.as_ref();
                shown = labels::choose(&masked, &xs, &ys, &radii, font, order, label_limit, cover);
                for (s, text) in shown.iter_mut().zip(&masked) {
                    *s &= !text.is_empty();
                }
                label_font = font;
            }
            node_order.retain(|&k| !node_hidden[k] && in_sight(k));
            let mut drawn = vec![false; m];
            edge_order.retain(|&i| !edge_hidden[i] && edge_in_sight(i));
            for &i in &edge_order {
                drawn[i] = true;
            }
            if let Some(texts) = &mut edge_labels {
                for (text, drawn) in texts.iter_mut().zip(drawn) {
                    if !drawn {
                        *text = None;
                    }
                }
            }
        }

        // For the viewer's selection, the colors it draws with, after those the scene uses, as
        // are a 3D scene's colors unfaded
        let main = table.colors.len();
        let unseen = unseen.then(|| {
            let index = |cs: &[usize], table: &mut Table| -> Vec<usize> {
                cs.iter().map(|&c| table.index(&pairs, c)).collect()
            };
            Unseen {
                x: at3.iter().map(|p| p[0]).collect(),
                y: at3.iter().map(|p| p[1]).collect(),
                z: at3.iter().map(|p| p[2]).collect(),
                r: enc.radii.clone(),
                border_width: std::mem::take(&mut plain_width),
                fill: index(&plain_fill, &mut table),
                border: index(&plain_border, &mut table),
                label_color: index(&plain_label, &mut table),
                opacity: std::mem::take(&mut unfaded_opacity),
                level: levels.map(|(node_level, _)| node_level.clone()),
            }
        });
        let selection = if viewer {
            let accent_border = darker(&mut pairs, &mut darkened, accent)?;
            let muted_border = darker(&mut pairs, &mut darkened, muted_node)?;
            let base = match levels {
                Some(_) => {
                    let mut base_fill = Vec::with_capacity(n);
                    let mut base_border = Vec::with_capacity(n);
                    for &c in &enc.node_color {
                        base_fill.push(table.index(&pairs, c));
                        let dk = darker(&mut pairs, &mut darkened, c)?;
                        base_border.push(table.index(&pairs, dk));
                    }
                    Some(Base {
                        fill: base_fill,
                        border: base_border,
                        color: edge_base.iter().map(|&c| table.index(&pairs, c)).collect(),
                        label_order: labels::priority(None, &enc.radii, &degree),
                    })
                }
                None => None,
            };
            let keys =
                (legend.is_truthy()? && !enc.keys.is_empty()).then(|| self.legend_keys(&enc.keys));
            Some(Selection {
                accent: table.index(&pairs, accent),
                accent_border: table.index(&pairs, accent_border),
                muted: table.index(&pairs, muted_node),
                muted_border: table.index(&pairs, muted_border),
                label: table.index(&pairs, label),
                muted_label: table.index(&pairs, muted_label),
                edge: table.index(&pairs, edge_default),
                node_colors: color_by_on,
                edge_colors: edge_color_by_on,
                extra: table.colors.split_off(main),
                base,
                keys,
            })
        } else {
            None
        };

        // For the viewer's filters, the numeric attributes
        let filters = if viewer { columns } else { Vec::new() };

        // Tooltips: a node's ID, and its label as well when it differs from the ID, since
        // either may be drawn under the node, then its attributes; an edge's ID, ends (named as
        // their labels are drawn, and in the order stored) and weight, then its attributes
        let lean = node_order.len() > lean_min || edge_order.len() > lean_min;
        let mut node_tips = Tips::new(py);
        let (id_key, label_key) = (intern!(py, "id").as_any(), intern!(py, "label").as_any());
        for k in 0..n {
            let mut head = vec![(node_tips.key(id_key)?, Cell::Text(self.names[k].clone()))];
            if let Some(l) = self.node_labels[k]
                .as_ref()
                .filter(|l| **l != self.names[k])
            {
                head.push((node_tips.key(label_key)?, Cell::Text(l.clone())));
            }
            node_tips.push(head, self.node_attrs[k].as_ref().map(|a| a.bind(py)))?;
            if let Some(over) = self.node_tip_over.get(&self.ids[k]) {
                node_tips.over(over.bind(py))?;
            }
        }
        node_tips.round()?;
        let mut edge_tips = Tips::new(py);
        let (edge_key, weight_key) = (intern!(py, "edge").as_any(), intern!(py, "weight").as_any());
        let arrow = if self.directed { "→" } else { "—" };
        for i in 0..m {
            let mut head = Vec::with_capacity(3);
            if let Some(id) = self.edge_ids[i] {
                head.push((edge_tips.key(id_key)?, Cell::Int(id)));
            }
            let (a, b) = self.tip_ends[i];
            let ends = format!("{} {arrow} {}", self.labels[a], self.labels[b]);
            head.push((edge_tips.key(edge_key)?, Cell::Text(ends)));
            if let Some(w) = self.weights[i] {
                head.push((edge_tips.key(weight_key)?, Cell::Float(w)));
            }
            edge_tips.push(head, self.edge_attrs[i].as_ref().map(|a| a.bind(py)))?;
            if let Some(over) = self.edge_ids[i].and_then(|id| self.edge_tip_over.get(&id)) {
                edge_tips.over(over.bind(py))?;
            }
        }
        edge_tips.round()?;
        // In lean SVG, an edge's tooltip is its row in one table of them
        let (edge_tip_table, edge_tip_json) = if lean {
            (Some(edge_tips.table(None)?), Vec::new())
        } else {
            (None, edge_tips.attrs_json()?)
        };
        let tip_tables = if viewer {
            Some((node_tips.table(None)?, edge_tips.table(Some(&edge_order))?))
        } else {
            None
        };
        // For the viewer's cluster force, the groups given, or those of a categorical
        // `color_by=`
        let cluster = match (&enc.node_groups, &self.color_by) {
            _ if !viewer && !stands => None,
            _ if cluster.is_some() => cluster,
            (Some(groups), Some(name)) => {
                let ranks = groups.ranks(py)?;
                let of = groups
                    .of
                    .iter()
                    .map(|g| g.map_or(0, |g| ranks[g] as u32 + 1));
                let mut names = vec![String::new(); ranks.len()];
                for (value, &rank) in groups.firsts.iter().zip(&ranks) {
                    names[rank] = value.bind(py).str()?.to_string();
                }
                Some((name.bind(py).str()?.to_string(), of.collect(), names))
            }
            _ => None,
        };
        // The groups of the nodes in the layout, in 3D, or as they are drawn at home in 2D (as
        // the viewer has them, and the SVG and images before the camera moves them); with
        // `groups` None, only where their stand-ins draw at most half as much at home (see
        // `stands::pays()`), the viewer's canvas taken as the frame
        let flat_home: Vec<[f64; 3]> = if space.is_none() && viewer && groups != Some(false) {
            (0..n).map(|k| [xs[k], ys[k], 0.0]).collect()
        } else {
            Vec::new()
        };
        let (home_at, dim): (&[[f64; 3]], usize) = match (&space, viewer) {
            (Some(_), _) => (&at3, 3),
            (None, true) => (&flat_home, 2),
            (None, false) => (&flat_at, 2),
        };
        let mut tree = (groups != Some(false) && (viewer || stands)).then(|| {
            groups::groups(
                home_at,
                dim,
                cluster.as_ref().map(|(_, of, _)| of.as_slice()),
            )
        });
        if groups.is_none() {
            let home = space.as_ref().map(Space::home);
            let shown: Vec<bool> = node_hidden.iter().map(|&h| !h).collect();
            let opacity = if unfaded_opacity.is_empty() {
                &edge_opacity
            } else {
                &unfaded_opacity
            };
            let drawn: Vec<bool> = (0..m)
                .map(|j| opacity[j] > 0.0 && !edge_hidden[j])
                .collect();
            let ends = (self.src.as_slice(), self.tgt.as_slice(), drawn.as_slice());
            tree = tree.filter(|tree| {
                let radii = &enc.radii;
                stands::pays(
                    tree,
                    home_at,
                    radii,
                    &shown,
                    home.as_ref(),
                    u,
                    ends,
                    self.directed,
                )
            });
        }
        let stands = stands && tree.is_some();
        let groups = if viewer { tree.take() } else { None };
        let opening = if opening_on {
            let muted_border = darker(&mut pairs, &mut darkened, muted_node)?;
            // In 3D, the nodes before the eye sees them, their colors in a palette of their own
            let world = space.map(|_| {
                let mut palette: Vec<Pair> = Vec::new();
                let mut at: FxHashMap<usize, usize> = FxHashMap::default();
                let mut index = |cs: &[usize]| -> Vec<usize> {
                    cs.iter()
                        .map(|&c| {
                            *at.entry(c).or_insert_with(|| {
                                palette.push(pairs.list[c].clone());
                                palette.len() - 1
                            })
                        })
                        .collect()
                };
                let (fill, border, label) = (
                    index(&plain_fill),
                    index(&plain_border),
                    index(&plain_label),
                );
                World {
                    x: at3.iter().map(|p| p[0]).collect(),
                    y: at3.iter().map(|p| p[1]).collect(),
                    z: at3.iter().map(|p| p[2]).collect(),
                    r: enc.radii.clone(),
                    border_width: std::mem::take(&mut plain_width),
                    fill,
                    border,
                    label,
                    palette,
                    surface: surface.clone(),
                    opacity: std::mem::take(&mut unfaded_opacity),
                }
            });
            Some(Opening {
                nodes: n,
                edges: m,
                laid: false,
                hidden: member_hidden,
                muted: (
                    pairs.list[muted_node].clone(),
                    pairs.list[muted_border].clone(),
                ),
                edge: pairs.list[edge_default].clone(),
                edge_width: enc.edge_width,
                edge_opacity: enc.opacity,
                bow: first_bow,
                texts: self.labels.clone(),
                lean_min,
                edge_tips: edge_tips.written()?,
                world,
            })
        } else {
            None
        };
        // The stand-ins' groups, of the nodes in the layout, and what they are drawn with
        let stand = if let (true, Some(tree)) = (stands, tree) {
            let at = if space.is_some() { &at3 } else { &flat_at };
            Some(stands::Stand {
                groups: tree,
                at,
                eye,
                flat,
                camera: camera.is_some(),
                seen,
                u,
                radii: &enc.radii,
                border_width: &plain_width,
                fill: &plain_fill,
                border: &plain_border,
                label: &plain_label,
                pairs: &pairs.list,
                surface,
                opacity: &unfaded_opacity,
                node_hidden: &node_hidden,
                edge_hidden: &edge_hidden,
                depth: &depth,
                behind: &behind,
                grow: &grow,
                texts: &self.labels,
                node_level,
                edge_level: levels.map(|(_, edge_level)| edge_level.as_slice()),
                degree: &degree,
                cluster: cluster
                    .as_ref()
                    .map(|(name, _, names)| (name.clone(), names.clone())),
                edge_tips: edge_tips.written()?,
                lean_min,
            })
        } else {
            None
        };
        let controls = selection.map(|selection| Controls {
            node_size: enc.node_size,
            edge_width: enc.edge_width,
            edge_opacity: enc.opacity,
            own_opacity: enc.opacities.is_some(),
            highlight: levels.map(|(_, edge_level)| (edge_level.clone(), enc.widths.clone())),
            selection,
            filters,
            cluster,
        });

        let mut scene = Scene {
            width,
            height,
            directed: self.directed,
            curved,
            lean,
            viewbox,
            colors: table.colors,
            legend: legend.unbind(),
            legend_w,
            legend_h,
            edge_tip_table,
            tip_tables,
            legend_off: if viewer { Vec::new() } else { off },
            entries: if viewer && keys_on {
                enc.entries
                    .iter()
                    .map(|(title, of, value)| (title.clone_ref(py), *of, value.clone_ref(py)))
                    .collect()
            } else {
                Vec::new()
            },
            controls,
            nodes: Nodes {
                ids: self.names.clone(),
                x: xs,
                y: ys,
                r: radii,
                fill,
                border,
                border_width,
                border_opacity,
                order: node_order,
                tips: node_tips.attrs_json()?,
                fill_opacity: Vec::new(),
                stands: None,
            },
            // The viewer has them without `show_labels`, for its controls
            labels: (show_labels || viewer).then(|| Labels {
                texts: self.labels.clone(),
                colors: label_colors,
                font_size: label_font,
                show: show_labels,
                order: label_order,
                limit: label_limit,
                auto: auto_limit,
                shown,
            }),
            edges: Edges {
                src: self.src.clone(),
                tgt: self.tgt.clone(),
                color: edge_color,
                width: edge_width,
                opacity: edge_opacity,
                bow: bows,
                loop_size: loop_sizes,
                route: routes,
                order: edge_order,
                tips: edge_tip_json,
                head,
            },
            edge_labels,
            space,
            unseen,
            levels: None,
            members,
            opening,
            groups,
        };
        if let Some(stand) = stand {
            stands::stand_in(&mut scene, stand)?;
        }
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parallel_edges_fan_out_and_loops_grow() {
        // From the Python renderer's _compute_edge_fans()
        let names = names(&["a", "b", "c"]);
        let (bows, loops) = fans(&names, &[0, 0, 1, 2, 2, 0], &[1, 1, 0, 2, 2, 2]);
        assert_eq!(bows, [-0.2, 0.0, -0.2, 0.0, 0.0, 0.0]);
        assert_eq!(loops, [1.0, 1.0, 1.0, 1.0, 1.6, 1.0]);
        let (bows, _) = fans(&names, &[0; 7], &[1; 7]);
        let step = 1.0 / 6.0;
        let want: Vec<f64> = (0..7).map(|k| (k as f64 - 3.0) * step).collect();
        assert_eq!(bows, want);
    }

    #[test]
    fn values_that_are_all_colors_are_stored_colors() {
        Python::with_gil(|py| {
            let values = |list: &[Option<PyObject>]| -> Values {
                list.iter()
                    .map(|v| v.as_ref().map(|v| v.clone_ref(py)))
                    .collect()
            };
            let text = |s: &str| Some(PyString::new(py, s).into_any().unbind());
            let colors = |list: &[Option<PyObject>]| {
                stored_colors(py, &Groups::new(py, &values(list)).unwrap())
            };
            let all = [
                text("#1F77B4"),
                None,
                text("red"),
                text("rgb(0 128 0 / 50%)"),
                text("#1F77B4"),
                text("#0f08"),
            ];
            let want = ["#1f77b4", "#ff0000", "#00800080", "#00ff0088"];
            assert_eq!(colors(&all), Some(want.map(String::from).to_vec()));
            // Values that aren't all colors, or aren't strings, are categories
            assert_eq!(colors(&[text("red"), text("left")]), None);
            let one = Some(1i32.into_pyobject(py).unwrap().into_any().unbind());
            assert_eq!(colors(&[text("red"), one]), None);
            assert_eq!(colors(&[None, None]), None);
        });
    }
}
