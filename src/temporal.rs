//! Time on a graph: the configuration that `Graph.set_time()` records, each edge's and node's
//! time in typed form, the index that views of a window of time search, and the views.
//!
//! Times are stored as `i64` keys that sort as the times do: microseconds since 1970 for
//! datetimes (in UTC for time-zone-aware ones), days since 1970-01-01 for dates, microseconds for
//! durations, the numbers themselves for integers, and for floats their bits, mapped so that the
//! keys sort as the floats do. The attribute dicts keep the values as they were given, so every
//! read of an attribute sees them unchanged, and writes to the time attributes go through the
//! graph, which keeps the keys in step with them.
//!
//! On a graph with time, every edge and node holds its time (untimed ones too, with no start),
//! and each time holds the configuration it was read under. So a graph built from the edges and
//! nodes of another (a subgraph, say) takes the configuration from the first edge or node it
//! receives, without the code that builds it knowing about time.

use std::ffi::CString;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::graph::{Edge, Graph, Node};

pub(crate) const NO_TIME: &str = "no time is set; call set_time() first";

/// The type of a graph's times
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeKind {
    Datetime,
    Date,
    Duration,
    Int,
    Float,
}

impl TimeKind {
    pub fn name(self) -> &'static str {
        match self {
            TimeKind::Datetime => "datetime",
            TimeKind::Date => "date",
            TimeKind::Duration => "duration",
            TimeKind::Int => "int",
            TimeKind::Float => "float",
        }
    }
}

/// What `set_time()` was given, and the type of the times it found
#[derive(Debug)]
pub struct TimeConfig {
    pub start: String,
    pub end: Option<String>,
    pub transit: bool,
    pub node_time: Option<String>,
    pub node_end: Option<String>,
    pub kind: TimeKind,
    /// The time zone of time-zone-aware datetimes (the first one's), or `None`
    pub tzinfo: Option<Py<PyAny>>,
}

impl TimeConfig {
    fn with_kind(&self, py: Python<'_>, kind: TimeKind) -> TimeConfig {
        TimeConfig {
            start: self.start.clone(),
            end: self.end.clone(),
            transit: self.transit,
            node_time: self.node_time.clone(),
            node_end: self.node_end.clone(),
            kind,
            tzinfo: self.tzinfo.as_ref().map(|tz| tz.clone_ref(py)),
        }
    }

    /// Whether `key` is one of the attributes that hold the edges' time
    fn is_edge_attr(&self, key: &str) -> bool {
        self.start == key || self.end.as_deref() == Some(key)
    }

    /// Whether `key` is one of the attributes that hold the nodes' lifetimes
    fn is_node_attr(&self, key: &str) -> bool {
        self.node_time.as_deref() == Some(key) || self.node_end.as_deref() == Some(key)
    }
}

/// An edge's time: none (an untimed edge), an event's (`end == start`) or a span's,
/// `[start, end)`, where an end of `None` leaves the span open
#[derive(Clone, Debug)]
pub struct EdgeTime {
    pub config: Arc<TimeConfig>,
    pub start: Option<i64>,
    pub end: Option<i64>,
}

impl EdgeTime {
    pub fn is_event(&self) -> bool {
        self.start.is_some() && self.end == self.start
    }
}

/// A node's declared lifetime, `[start, end)`. A start of `None` is inferred (from the node's
/// first edge), and an end of `None` means the node still exists.
#[derive(Clone, Debug)]
pub struct NodeTime {
    pub config: Arc<TimeConfig>,
    pub start: Option<i64>,
    pub end: Option<i64>,
}

/// A float's key: its bits as an integer, with the negative floats' order reversed so that the
/// keys sort as the floats do (and consecutive floats have consecutive keys)
pub fn float_key(x: f64) -> i64 {
    let x = if x == 0.0 { 0.0 } else { x }; // -0.0 and 0.0 are the same time
    let bits = x.to_bits() as i64;
    bits ^ ((bits >> 63) & i64::MAX)
}

/// The float whose key this is
pub fn key_float(key: i64) -> f64 {
    f64::from_bits((key ^ ((key >> 63) & i64::MAX)) as u64)
}

/// A time in the units in which it's compared and subtracted
#[derive(Clone, Copy, Debug)]
pub enum Val {
    I(i64),
    F(f64),
}

impl Val {
    fn key(self, kind: TimeKind) -> i64 {
        match (kind, self) {
            (TimeKind::Float, _) => float_key(self.as_f64()),
            (_, Val::I(i)) => i,
            // Not reached: reading a float makes the graph's times floats
            (_, Val::F(f)) => f as i64,
        }
    }

    fn as_f64(self) -> f64 {
        match self {
            Val::I(i) => i as f64,
            Val::F(f) => f,
        }
    }

    fn lt(self, other: Val) -> bool {
        match (self, other) {
            (Val::I(a), Val::I(b)) => a < b,
            _ => self.as_f64() < other.as_f64(),
        }
    }
}

/// A key in the units in which times are compared and subtracted, as Python sees them: an
/// integer (microseconds, days or the number itself), or a float for float times
fn key_value(py: Python<'_>, kind: TimeKind, key: Option<i64>) -> PyResult<PyObject> {
    Ok(match key {
        None => py.None(),
        Some(key) if kind == TimeKind::Float => {
            key_float(key).into_pyobject(py)?.into_any().unbind()
        }
        Some(key) => key.into_pyobject(py)?.into_any().unbind(),
    })
}

/// The kinds of time, with integers and floats together as numbers
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cat {
    Datetime,
    Date,
    Duration,
    Number,
}

impl Cat {
    fn of(kind: TimeKind) -> Cat {
        match kind {
            TimeKind::Datetime => Cat::Datetime,
            TimeKind::Date => Cat::Date,
            TimeKind::Duration => Cat::Duration,
            TimeKind::Int | TimeKind::Float => Cat::Number,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Cat::Datetime => "datetime",
            Cat::Date => "date",
            Cat::Duration => "duration",
            Cat::Number => "number",
        }
    }
}

/// What a Python value is as a time
#[derive(Clone, Copy)]
enum Found {
    Datetime { aware: bool },
    Date,
    Duration,
    Int,
    Float,
}

impl Found {
    fn cat(self) -> Cat {
        match self {
            Found::Datetime { .. } => Cat::Datetime,
            Found::Date => Cat::Date,
            Found::Duration => Cat::Duration,
            Found::Int | Found::Float => Cat::Number,
        }
    }
}

/// The Python types and constants that reading and writing times needs
struct Types {
    datetime: Py<PyAny>,
    date: Py<PyAny>,
    timedelta: Py<PyAny>,
    integral: Py<PyAny>,
    real: Py<PyAny>,
    epoch: Py<PyAny>,
    epoch_utc: Py<PyAny>,
    one_us: Py<PyAny>,
}

static TYPES: GILOnceCell<Types> = GILOnceCell::new();

/// `date(1970, 1, 1).toordinal()`
const UNIX_ORDINAL: i64 = 719_163;

fn types(py: Python<'_>) -> PyResult<&'static Types> {
    TYPES.get_or_try_init(py, || {
        let datetime = py.import("datetime")?;
        let numbers = py.import("numbers")?;
        let dt = datetime.getattr("datetime")?;
        let td = datetime.getattr("timedelta")?;
        let utc = datetime.getattr("timezone")?.getattr("utc")?;
        Ok(Types {
            epoch: dt.call1((1970, 1, 1))?.unbind(),
            epoch_utc: dt.call1((1970, 1, 1, 0, 0, 0, 0, utc))?.unbind(),
            one_us: td.call1((0, 0, 1))?.unbind(),
            datetime: dt.unbind(),
            date: datetime.getattr("date")?.unbind(),
            timedelta: td.unbind(),
            integral: numbers.getattr("Integral")?.unbind(),
            real: numbers.getattr("Real")?.unbind(),
        })
    })
}

fn classify(value: &Bound<'_, PyAny>) -> PyResult<Option<Found>> {
    let py = value.py();
    if value.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Some(Found::Int));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(Found::Float));
    }
    let t = types(py)?;
    // `datetime` before `date`, which it subclasses
    if value.is_instance(t.datetime.bind(py))? {
        let aware =
            !value.getattr("tzinfo")?.is_none() && !value.call_method0("utcoffset")?.is_none();
        return Ok(Some(Found::Datetime { aware }));
    }
    if value.is_instance(t.date.bind(py))? {
        return Ok(Some(Found::Date));
    }
    if value.is_instance(t.timedelta.bind(py))? {
        return Ok(Some(Found::Duration));
    }
    if value.is_instance(t.integral.bind(py))? {
        return Ok(Some(Found::Int));
    }
    if value.is_instance(t.real.bind(py))? {
        return Ok(Some(Found::Float));
    }
    Ok(None)
}

/// A value of a kind of time as the time it is, or `None` if it doesn't fit in 64 bits
fn encode(value: &Bound<'_, PyAny>, found: Found) -> PyResult<Option<Val>> {
    let py = value.py();
    let t = types(py)?;
    let int = |v: Bound<'_, PyAny>| v.extract::<i64>().ok();
    Ok(match found {
        Found::Datetime { aware } => {
            let epoch = if aware { &t.epoch_utc } else { &t.epoch };
            int(value.sub(epoch.bind(py))?.floor_div(t.one_us.bind(py))?).map(Val::I)
        }
        Found::Date => int(value.call_method0("toordinal")?).map(|d| Val::I(d - UNIX_ORDINAL)),
        Found::Duration => int(value.floor_div(t.one_us.bind(py))?).map(Val::I),
        Found::Int => int(value.clone()).map(Val::I),
        Found::Float => Some(Val::F(value.extract::<f64>()?)),
    })
}

fn repr(py: Python<'_>, name: &str) -> PyResult<String> {
    Ok(PyString::new(py, name).repr()?.to_string())
}

/// Reads times from attribute values and checks that they're all of one type: as `set_time()`
/// does over every edge and node, or against the graph's type, as a write does
pub(crate) struct Scan {
    cat: Option<Cat>,
    aware: bool,
    tzinfo: Option<Py<PyAny>>,
    floats: bool,
    /// What the type is checked against, in messages
    against: &'static str,
}

impl Scan {
    pub fn new() -> Self {
        Scan {
            cat: None,
            aware: false,
            tzinfo: None,
            floats: false,
            against: "the times before it",
        }
    }

    pub fn for_config(py: Python<'_>, config: &TimeConfig) -> Self {
        Scan {
            cat: Some(Cat::of(config.kind)),
            aware: config.tzinfo.is_some(),
            tzinfo: config.tzinfo.as_ref().map(|tz| tz.clone_ref(py)),
            floats: config.kind == TimeKind::Float,
            against: "the graph's times",
        }
    }

    /// The kind of the times read so far
    fn kind(&self) -> Option<TimeKind> {
        self.cat.map(|cat| match cat {
            Cat::Datetime => TimeKind::Datetime,
            Cat::Date => TimeKind::Date,
            Cat::Duration => TimeKind::Duration,
            Cat::Number if self.floats => TimeKind::Float,
            Cat::Number => TimeKind::Int,
        })
    }

    /// `value`, the attribute `attr` of `whose` (`"edge 3"`), as a time
    fn read(&mut self, value: &Bound<'_, PyAny>, whose: &str, attr: &str) -> PyResult<Val> {
        let py = value.py();
        let Some(found) = classify(value)? else {
            return Err(PyTypeError::new_err(format!(
                "{whose}'s {} is {}, which isn't a time (a datetime, date, duration or number)",
                repr(py, attr)?,
                value.repr()?
            )));
        };
        let Some(val) = encode(value, found)? else {
            return Err(PyValueError::new_err(format!(
                "{whose}'s {} is {}, which is too far from 1970 to be stored as a time",
                repr(py, attr)?,
                value.repr()?
            )));
        };
        if let Val::F(f) = val {
            if f.is_nan() {
                return Err(PyValueError::new_err(format!(
                    "{whose}'s {} is NaN",
                    repr(py, attr)?
                )));
            }
        }
        let cat = found.cat();
        match self.cat {
            None => {
                self.cat = Some(cat);
                if let Found::Datetime { aware } = found {
                    self.aware = aware;
                    if aware {
                        self.tzinfo = Some(value.getattr("tzinfo")?.unbind());
                    }
                }
            }
            Some(known) if known != cat => {
                return Err(PyValueError::new_err(format!(
                    "{whose}'s {} is a {}, but {} are {}s",
                    repr(py, attr)?,
                    cat.name(),
                    self.against,
                    known.name()
                )));
            }
            _ => {
                if let Found::Datetime { aware } = found {
                    if aware != self.aware {
                        return Err(PyValueError::new_err(format!(
                            "{whose}'s {} mixes naive and time-zone-aware datetimes with {}",
                            repr(py, attr)?,
                            self.against
                        )));
                    }
                }
            }
        }
        if matches!(val, Val::F(_)) {
            self.floats = true;
        }
        Ok(val)
    }
}

/// An attribute being given a value, standing in for the dict's value of that attribute
type Override<'a, 'py> = Option<(&'a str, &'a Bound<'py, PyAny>)>;

/// The attribute `key`, from `set` if it's the one being set, or else from the dict; `None`
/// when it's missing or `None`
fn get_attr<'py>(
    attrs: Option<&Bound<'py, PyDict>>,
    key: &str,
    set: Override<'_, 'py>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = match set {
        Some((k, v)) if k == key => Some(v.clone()),
        _ => match attrs {
            Some(attrs) => attrs.get_item(key)?,
            None => None,
        },
    };
    Ok(value.filter(|v| !v.is_none()))
}

/// An edge's time from its attributes: `(start, end)`, with `end == Some(start)` for an event,
/// or `None` if it has no start
type EdgeRead = Option<(Val, Option<Val>)>;

fn read_edge<'py>(
    scan: &mut Scan,
    config: &TimeConfig,
    id: u64,
    attrs: Option<&Bound<'py, PyDict>>,
    set: Override<'_, 'py>,
) -> PyResult<EdgeRead> {
    let Some(start_value) = get_attr(attrs, &config.start, set)? else {
        return Ok(None);
    };
    let whose = format!("edge {id}");
    let start = scan.read(&start_value, &whose, &config.start)?;
    let Some(end_name) = config.end.as_deref() else {
        return Ok(Some((start, Some(start))));
    };
    match get_attr(attrs, end_name, set)? {
        Some(end_value) => {
            let end = scan.read(&end_value, &whose, end_name)?;
            if end.lt(start) {
                return Err(PyValueError::new_err(format!(
                    "edge {id} ends ({}) before it starts ({})",
                    end_value.repr()?,
                    start_value.repr()?
                )));
            }
            Ok(Some((start, Some(end))))
        }
        None if config.transit => Err(PyValueError::new_err(format!(
            "edge {id} has no {}; a transit span needs an end",
            repr(start_value.py(), end_name)?
        ))),
        None => Ok(Some((start, None))),
    }
}

fn edge_keys(kind: TimeKind, read: EdgeRead) -> (Option<i64>, Option<i64>) {
    match read {
        None => (None, None),
        Some((start, end)) => (Some(start.key(kind)), end.map(|e| e.key(kind))),
    }
}

/// A node's declared lifetime from its attributes, `(start, end)`
fn read_node<'py>(
    scan: &mut Scan,
    config: &TimeConfig,
    id: u64,
    attrs: Option<&Bound<'py, PyDict>>,
    set: Override<'_, 'py>,
) -> PyResult<(Option<Val>, Option<Val>)> {
    let whose = format!("node {id}");
    let mut read = |name: &Option<String>| -> PyResult<Option<Val>> {
        let Some(name) = name else { return Ok(None) };
        match get_attr(attrs, name, set)? {
            Some(value) => Ok(Some(scan.read(&value, &whose, name)?)),
            None => Ok(None),
        }
    };
    let start = read(&config.node_time)?;
    let end = read(&config.node_end)?;
    Ok((start, end))
}

/// A key as the Python value of the graph's type, for messages
fn decode(py: Python<'_>, config: &TimeConfig, key: i64) -> PyResult<PyObject> {
    let t = types(py)?;
    let micros = || t.timedelta.bind(py).call1((0, 0, key));
    Ok(match config.kind {
        TimeKind::Datetime => match &config.tzinfo {
            Some(tz) => t
                .epoch_utc
                .bind(py)
                .add(micros()?)?
                .call_method1("astimezone", (tz.bind(py),))?
                .unbind(),
            None => t.epoch.bind(py).add(micros()?)?.unbind(),
        },
        TimeKind::Date => t
            .date
            .bind(py)
            .call_method1("fromordinal", (key + UNIX_ORDINAL,))?
            .unbind(),
        TimeKind::Duration => micros()?.unbind(),
        TimeKind::Int | TimeKind::Float => key_value(py, config.kind, Some(key))?,
    })
}

/// A window of time as bounds on keys. An event is in it when `lo_event <= start <= hi`, and a
/// span (or a lifetime) when it starts no later than `hi` and ends at or after `lo_span`, the
/// first key after the window's start (spans are half-open).
pub(crate) struct Bounds {
    lo_event: i128,
    lo_span: i128,
    hi: i128,
}

impl Bounds {
    /// The window from `lo` to `hi` (`None` for no bound), values of the graph's type, with
    /// `closed` as in Polars
    pub fn new(
        config: &TimeConfig,
        lo: Option<&Bound<'_, PyAny>>,
        hi: Option<&Bound<'_, PyAny>>,
        closed: &str,
    ) -> PyResult<Bounds> {
        let lo_closed = matches!(closed, "left" | "both");
        let hi_closed = matches!(closed, "right" | "both");
        let (lo_event, lo_span) = match lo {
            Some(lo) => {
                let lo = bound_val(lo)?;
                (
                    lower(config.kind, lo, !lo_closed),
                    lower(config.kind, lo, true),
                )
            }
            None => (i128::MIN, i128::MIN),
        };
        let hi = match hi {
            Some(hi) => upper(config.kind, bound_val(hi)?, hi_closed),
            None => i128::MAX,
        };
        Ok(Bounds {
            lo_event,
            lo_span,
            hi,
        })
    }

    /// Whether the time from `start` to `end` meets the window, with a start of `None` for
    /// "always" and an end of `None` for "still open"; equal ends make an event
    pub fn meets(&self, start: Option<i64>, end: Option<i64>) -> bool {
        match (start, end) {
            (Some(s), Some(e)) if s == e => {
                let s = s as i128;
                self.lo_event <= s && s <= self.hi
            }
            _ => {
                start.is_none_or(|s| s as i128 <= self.hi)
                    && end.is_none_or(|e| e as i128 >= self.lo_span)
            }
        }
    }
}

fn bound_val(value: &Bound<'_, PyAny>) -> PyResult<Val> {
    let py = value.py();
    let Some(found) = classify(value)? else {
        return Err(PyTypeError::new_err(format!(
            "{} isn't a time",
            value.repr()?
        )));
    };
    if let Some(val) = encode(value, found)? {
        return Ok(val);
    }
    // Beyond what a key can hold, so beyond every time
    let zero = match found {
        Found::Duration => types(py)?.timedelta.bind(py).call0()?,
        _ => 0i64.into_pyobject(py)?.into_any(),
    };
    Ok(Val::F(if value.gt(zero)? {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }))
}

/// The least key at or above `value` (above it if `open`)
fn lower(kind: TimeKind, value: Val, open: bool) -> i128 {
    let open = open as i128;
    match (kind, value) {
        (_, Val::F(f)) if f.is_infinite() => infinite(f),
        (TimeKind::Float, _) => float_key(value.as_f64()) as i128 + open,
        (_, Val::I(i)) => i as i128 + open,
        (_, Val::F(f)) if f.fract() == 0.0 => f as i128 + open,
        (_, Val::F(f)) => f.ceil() as i128,
    }
}

/// The greatest key at or below `value` (below it unless `closed`)
fn upper(kind: TimeKind, value: Val, closed: bool) -> i128 {
    let open = !closed as i128;
    match (kind, value) {
        (_, Val::F(f)) if f.is_infinite() => infinite(f),
        (TimeKind::Float, _) => float_key(value.as_f64()) as i128 - open,
        (_, Val::I(i)) => i as i128 - open,
        (_, Val::F(f)) if f.fract() == 0.0 => f as i128 - open,
        (_, Val::F(f)) => f.floor() as i128,
    }
}

fn infinite(f: f64) -> i128 {
    if f > 0.0 {
        i128::MAX
    } else {
        i128::MIN
    }
}

/// Spans per block of the span index, which keeps each block's latest end
const BLOCK: usize = 32;

/// The timed edges sorted by start, for finding the edges in a window without a pass over all
/// of them. Events and spans are kept apart: the events in a window are one run of the sorted
/// events, and the spans are among those that start no later than the window's end, where a
/// block whose latest end is before the window's start is skipped whole.
#[derive(Debug, Default)]
pub(crate) struct TimeIndex {
    /// (start, position in `Graph::edges`) of each event, sorted
    events: Vec<(i64, usize)>,
    /// (start, end, position) of each span, sorted by start
    spans: Vec<(i64, Option<i64>, usize)>,
    /// The latest end in each block of `BLOCK` spans (`i128::MAX` if one is open)
    block_end: Vec<i128>,
    /// Each node's earliest edge start, where an undeclared lifetime starts
    first_start: FxHashMap<u64, i64>,
}

impl TimeIndex {
    pub fn build(edges: &[Edge]) -> Self {
        let mut index = TimeIndex::default();
        for (position, edge) in edges.iter().enumerate() {
            let Some(time) = &edge.time else { continue };
            let Some(start) = time.start else { continue };
            if time.is_event() {
                index.events.push((start, position));
            } else {
                index.spans.push((start, time.end, position));
            }
            index.note_start(edge, start);
        }
        index.events.sort_unstable();
        index.spans.sort_unstable();
        index.block_end = index
            .spans
            .chunks(BLOCK)
            .map(|block| block.iter().map(|&(_, e, _)| end_key(e)).max().unwrap())
            .collect();
        index
    }

    fn note_start(&mut self, edge: &Edge, start: i64) {
        for node in [edge.source, edge.target] {
            self.first_start
                .entry(node)
                .and_modify(|s| *s = (*s).min(start))
                .or_insert(start);
        }
    }

    /// Record an edge appended at `position`, or return `false` if it would have to go before
    /// edges already indexed (and the index must be built again)
    pub fn push(&mut self, edge: &Edge, position: usize) -> bool {
        let Some(time) = &edge.time else {
            return true;
        };
        let Some(start) = time.start else {
            return true;
        };
        if time.is_event() {
            if self.events.last().is_some_and(|&(s, _)| s > start) {
                return false;
            }
            self.events.push((start, position));
        } else {
            if self.spans.last().is_some_and(|&(s, _, _)| s > start) {
                return false;
            }
            if self.spans.len() % BLOCK == 0 {
                self.block_end.push(end_key(time.end));
            } else {
                let last = self.block_end.last_mut().unwrap();
                *last = (*last).max(end_key(time.end));
            }
            self.spans.push((start, time.end, position));
        }
        self.note_start(edge, start);
        true
    }

    /// The positions of the edges in the window, in increasing order
    pub fn positions(&self, bounds: &Bounds) -> Vec<usize> {
        let first = self
            .events
            .partition_point(|&(s, _)| (s as i128) < bounds.lo_event);
        let last = self
            .events
            .partition_point(|&(s, _)| (s as i128) <= bounds.hi);
        let mut out: Vec<usize> = self.events[first..last.max(first)]
            .iter()
            .map(|&(_, p)| p)
            .collect();
        let started = self
            .spans
            .partition_point(|&(s, _, _)| (s as i128) <= bounds.hi);
        for (block, spans) in self.spans[..started].chunks(BLOCK).enumerate() {
            if self.block_end[block] < bounds.lo_span {
                continue;
            }
            out.extend(
                spans
                    .iter()
                    .filter(|&&(_, e, _)| end_key(e) >= bounds.lo_span)
                    .map(|&(_, _, p)| p),
            );
        }
        out.sort_unstable();
        out
    }
}

fn end_key(end: Option<i64>) -> i128 {
    end.map_or(i128::MAX, |e| e as i128)
}

/// The times of every edge and node, read and checked but not yet stored
struct Read {
    config: TimeConfig,
    edges: Vec<EdgeRead>,
    /// Each node's declared lifetime, by ID
    nodes: FxHashMap<u64, (Option<Val>, Option<Val>)>,
    untimed: Vec<u64>,
    n_with_end: usize,
    n_declared: usize,
}

impl Read {
    /// Check that no node ends before it starts, its start being declared or else its first
    /// edge's
    fn check_lifetimes(&self, py: Python<'_>, graph: &Graph) -> PyResult<()> {
        if self.config.node_end.is_none() {
            return Ok(());
        }
        let kind = self.config.kind;
        let mut first: FxHashMap<u64, i64> = FxHashMap::default();
        for (edge, read) in graph.edges.iter().zip(&self.edges) {
            if let Some((start, _)) = read {
                let start = start.key(kind);
                for node in [edge.source, edge.target] {
                    first
                        .entry(node)
                        .and_modify(|s| *s = (*s).min(start))
                        .or_insert(start);
                }
            }
        }
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let (start, end) = self.nodes[&id];
            let start = start
                .map(|v| v.key(kind))
                .or_else(|| first.get(&id).copied());
            if let (Some(s), Some(e)) = (start, end.map(|v| v.key(kind))) {
                if e < s {
                    return Err(node_ends_early(py, &self.config, id, s, e));
                }
            }
        }
        Ok(())
    }
}

/// The time of an edge whose attributes `attrs` merge those of edges with the times `times`
/// (the one whose values win first): read from `attrs` under the configuration of the first
/// with one. `None` if none has one, or if `attrs` don't hold a time of that configuration's
/// type, in which case the graph receiving the edge reads it.
pub(crate) fn merged_edge_time(
    py: Python<'_>,
    id: u64,
    attrs: &Option<Py<PyDict>>,
    times: &[Option<&EdgeTime>],
) -> Option<Box<EdgeTime>> {
    let config = times.iter().flatten().next()?.config.clone();
    let mut scan = Scan::for_config(py, &config);
    let attrs = attrs.as_ref().map(|a| a.bind(py));
    let read = read_edge(&mut scan, &config, id, attrs, None).ok()?;
    if scan.kind() != Some(config.kind) {
        return None;
    }
    let (start, end) = edge_keys(config.kind, read);
    Some(Box::new(EdgeTime { config, start, end }))
}

/// `merged_edge_time()` for a node
pub(crate) fn merged_node_time(
    py: Python<'_>,
    id: u64,
    attrs: &Option<Py<PyDict>>,
    times: &[Option<&NodeTime>],
) -> Option<Box<NodeTime>> {
    let config = times.iter().flatten().next()?.config.clone();
    let mut scan = Scan::for_config(py, &config);
    let attrs = attrs.as_ref().map(|a| a.bind(py));
    let (start, end) = read_node(&mut scan, &config, id, attrs, None).ok()?;
    if scan.kind() != Some(config.kind) {
        return None;
    }
    let kind = config.kind;
    Some(Box::new(NodeTime {
        config,
        start: start.map(|v| v.key(kind)),
        end: end.map(|v| v.key(kind)),
    }))
}

fn same_config(a: &Option<Arc<TimeConfig>>, b: &Option<Arc<TimeConfig>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

fn node_ends_early(py: Python<'_>, config: &TimeConfig, id: u64, start: i64, end: i64) -> PyErr {
    let reprs = (|| -> PyResult<(String, String)> {
        Ok((
            decode(py, config, end)?.bind(py).repr()?.to_string(),
            decode(py, config, start)?.bind(py).repr()?.to_string(),
        ))
    })();
    match reprs {
        Ok((e, s)) => PyValueError::new_err(format!("node {id} ends ({e}) before it starts ({s})")),
        Err(err) => err,
    }
}

/// What `set_time()` found: the untimed edges' IDs (in increasing order), the number of edges
/// with an end, and the number of nodes with a declared start
pub(crate) type TimeCounts = (Vec<u64>, usize, usize);

/// The timed edges' IDs, sources, targets, starts and ends
pub(crate) type TimedEdges = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<PyObject>, Vec<PyObject>);

/// The nodes' IDs, starts and ends, and the number with a declared start
pub(crate) type Lifetimes = (Vec<u64>, Vec<PyObject>, Vec<PyObject>, usize);

impl Graph {
    fn time_index(&self) -> &TimeIndex {
        self.time_index
            .get_or_init(|| TimeIndex::build(&self.edges))
    }

    fn configured(&self) -> PyResult<&Arc<TimeConfig>> {
        self.time
            .as_ref()
            .ok_or_else(|| PyValueError::new_err(NO_TIME))
    }

    /// Read every edge's and node's time under `config` (whose kind is settled by what's read)
    fn read_times(&self, py: Python<'_>, mut config: TimeConfig, mut scan: Scan) -> PyResult<Read> {
        let mut edges = Vec::with_capacity(self.edges.len());
        let (mut untimed, mut n_with_end) = (Vec::new(), 0);
        for edge in &self.edges {
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py));
            let read = read_edge(&mut scan, &config, edge.id, attrs, None)?;
            match read {
                None => untimed.push(edge.id),
                Some((_, Some(_))) if config.end.is_some() => n_with_end += 1,
                _ => {}
            }
            edges.push(read);
        }
        untimed.sort_unstable();
        // The nodes' starts and then their ends, each in ID order
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let mut nodes: FxHashMap<u64, (Option<Val>, Option<Val>)> = FxHashMap::default();
        let mut n_declared = 0;
        for (name, is_start) in [(&config.node_time, true), (&config.node_end, false)] {
            let Some(name) = name else { continue };
            for &id in &ids {
                let attrs = self.nodes[&id].attributes.as_ref().map(|a| a.bind(py));
                let Some(value) = get_attr(attrs, name, None)? else {
                    continue;
                };
                let val = scan.read(&value, &format!("node {id}"), name)?;
                let entry = nodes.entry(id).or_default();
                if is_start {
                    entry.0 = Some(val);
                    n_declared += 1;
                } else {
                    entry.1 = Some(val);
                }
            }
        }
        if let Some(kind) = scan.kind() {
            config.kind = kind;
        }
        config.tzinfo = scan.tzinfo.take();
        let read = Read {
            config,
            edges,
            nodes,
            untimed,
            n_with_end,
            n_declared,
        };
        read.check_lifetimes(py, self)?;
        Ok(read)
    }

    /// Store times read by `read_times()`
    fn store_times(&mut self, read: Read) {
        let config = Arc::new(read.config);
        let kind = config.kind;
        for (edge, times) in self.edges.iter_mut().zip(read.edges) {
            let (start, end) = edge_keys(kind, times);
            edge.time = Some(Box::new(EdgeTime {
                config: config.clone(),
                start,
                end,
            }));
        }
        let mut declared = read.nodes;
        for node in self.nodes.values_mut() {
            let (start, end) = declared.remove(&node.id).unwrap_or_default();
            node.time = Some(Box::new(NodeTime {
                config: config.clone(),
                start: start.map(|v| v.key(kind)),
                end: end.map(|v| v.key(kind)),
            }));
        }
        self.time = Some(config);
        self.time_off = false;
        self.time_index.take();
    }

    /// Record the time configuration, reading and checking every edge's and node's time
    pub(crate) fn set_time_config(
        &mut self,
        py: Python<'_>,
        start: String,
        end: Option<String>,
        transit: bool,
        node_time: Option<String>,
        node_end: Option<String>,
    ) -> PyResult<TimeCounts> {
        let config = TimeConfig {
            start,
            end,
            transit,
            node_time,
            node_end,
            kind: TimeKind::Int,
            tzinfo: None,
        };
        let read = self.read_times(py, config, Scan::new())?;
        if read.untimed.len() == self.edges.len() {
            return Err(PyValueError::new_err(format!(
                "no edge has the attribute {}",
                repr(py, &read.config.start)?
            )));
        }
        let counts = (read.untimed.clone(), read.n_with_end, read.n_declared);
        self.store_times(read);
        Ok(counts)
    }

    /// Remove the time configuration, leaving a static graph
    pub(crate) fn remove_time(&mut self) {
        for edge in &mut self.edges {
            edge.time = None;
        }
        for node in self.nodes.values_mut() {
            node.time = None;
        }
        self.time = None;
        self.time_index.take();
    }

    /// Take the configuration of an edge or node received by a graph that has none, reading
    /// what the graph already holds under it
    fn adopt_time(&mut self, py: Python<'_>, config: &Arc<TimeConfig>) -> PyResult<()> {
        if self.edges.is_empty() && self.nodes.is_empty() {
            self.time = Some(config.clone());
            return Ok(());
        }
        let scan = Scan::for_config(py, config);
        let read = self.read_times(py, config.with_kind(py, config.kind), scan)?;
        self.store_times(read);
        Ok(())
    }

    /// The graph's configuration once `scan` has read a value: with float times if it read a
    /// float and the times have been integers, whose keys are then converted
    fn settle_kind(&mut self, py: Python<'_>, scan: &Scan) -> Arc<TimeConfig> {
        let config = self.time.clone().expect("a time configuration");
        if config.kind != TimeKind::Int || scan.kind() != Some(TimeKind::Float) {
            return config;
        }
        let floats = Arc::new(config.with_kind(py, TimeKind::Float));
        let convert = |key: &mut Option<i64>| *key = key.map(|k| float_key(k as f64));
        for edge in &mut self.edges {
            if let Some(time) = &mut edge.time {
                time.config = floats.clone();
                convert(&mut time.start);
                convert(&mut time.end);
            }
        }
        for node in self.nodes.values_mut() {
            if let Some(time) = &mut node.time {
                time.config = floats.clone();
                convert(&mut time.start);
                convert(&mut time.end);
            }
        }
        self.time = Some(floats.clone());
        self.time_index.take();
        floats
    }

    /// The time of an edge about to be stored with ID `id`, under the graph's configuration:
    /// the time it carries (`carried`) if that was read under it, or else read from `attrs`,
    /// with `set` (an attribute being given a value) in place of the dict's value. A graph
    /// with no configuration takes the carried time's.
    pub(crate) fn edge_time<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
        attrs: Option<&Bound<'py, PyDict>>,
        carried: Option<Box<EdgeTime>>,
        set: Override<'_, 'py>,
    ) -> PyResult<Option<Box<EdgeTime>>> {
        if self.time_off {
            return Ok(None);
        }
        if self.time.is_none() {
            match &carried {
                None => return Ok(None),
                Some(time) => self.adopt_time(py, &time.config.clone())?,
            }
        }
        let config = self.time.clone().expect("a time configuration");
        if let Some(time) = carried {
            if set.is_none() && Arc::ptr_eq(&time.config, &config) {
                return Ok(Some(time));
            }
        }
        let mut scan = Scan::for_config(py, &config);
        let read = read_edge(&mut scan, &config, id, attrs, set)?;
        let config = self.settle_kind(py, &scan);
        let (start, end) = edge_keys(config.kind, read);
        Ok(Some(Box::new(EdgeTime { config, start, end })))
    }

    /// The time of a node about to be stored, as `edge_time()` gives an edge's
    pub(crate) fn node_time<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
        attrs: Option<&Bound<'py, PyDict>>,
        carried: Option<Box<NodeTime>>,
        set: Override<'_, 'py>,
    ) -> PyResult<Option<Box<NodeTime>>> {
        if self.time_off {
            return Ok(None);
        }
        if self.time.is_none() {
            match &carried {
                None => return Ok(None),
                Some(time) => self.adopt_time(py, &time.config.clone())?,
            }
        }
        let config = self.time.clone().expect("a time configuration");
        if let Some(time) = carried {
            if set.is_none() && Arc::ptr_eq(&time.config, &config) {
                return Ok(Some(time));
            }
        }
        let mut scan = Scan::for_config(py, &config);
        let (start, end) = read_node(&mut scan, &config, id, attrs, set)?;
        let config = self.settle_kind(py, &scan);
        let kind = config.kind;
        Ok(Some(Box::new(NodeTime {
            config,
            start: start.map(|v| v.key(kind)),
            end: end.map(|v| v.key(kind)),
        })))
    }

    /// Give `edge` its time for being stored, as `edge_time()` does, raising if it's wrong
    pub(crate) fn time_edge(&mut self, edge: &mut Edge) -> PyResult<()> {
        if self.time.is_none() && edge.time.is_none() {
            return Ok(());
        }
        Python::with_gil(|py| {
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let carried = edge.time.take();
            edge.time = self.edge_time(py, edge.id, attrs.as_ref(), carried, None)?;
            Ok(())
        })
    }

    /// Give `node` its time for being stored, as `node_time()` does, raising if it's wrong
    pub(crate) fn time_node(&mut self, node: &mut Node) -> PyResult<()> {
        if self.time.is_none() && node.time.is_none() {
            return Ok(());
        }
        Python::with_gil(|py| {
            let attrs = node.attributes.as_ref().map(|a| a.bind(py).clone());
            let carried = node.time.take();
            node.time = self.node_time(py, node.id, attrs.as_ref(), carried, None)?;
            Ok(())
        })
    }

    /// Give each of `edges`, about to be stored with their IDs, its time, as `time_edge()`
    /// does, before any is stored, so that one that's wrong leaves the graph as it was
    pub(crate) fn time_edges(&mut self, edges: &mut [Edge]) -> PyResult<()> {
        if self.time.is_none() {
            return Ok(());
        }
        Python::with_gil(|py| loop {
            let before = self.time.clone();
            for edge in edges.iter_mut() {
                let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
                let carried = edge.time.take();
                edge.time = self.edge_time(py, edge.id, attrs.as_ref(), carried, None)?;
            }
            // A float part way through makes the times floats, so the edges before it are
            // read again
            if same_config(&before, &self.time) {
                return Ok(());
            }
        })
    }

    /// `time_edges()` for nodes
    pub(crate) fn time_nodes(&mut self, nodes: &mut [Node]) -> PyResult<()> {
        if self.time.is_none() {
            return Ok(());
        }
        Python::with_gil(|py| loop {
            let before = self.time.clone();
            for node in nodes.iter_mut() {
                let attrs = node.attributes.as_ref().map(|a| a.bind(py).clone());
                let carried = node.time.take();
                node.time = self.node_time(py, node.id, attrs.as_ref(), carried, None)?;
            }
            if same_config(&before, &self.time) {
                return Ok(());
            }
        })
    }

    /// Give `edge` its time for being stored in a graph that a method is building: as
    /// `time_edge()`, but where its time can't be read under the graph's configuration (the
    /// edges of two graphs with different times, say), the graph is left without time, with a
    /// warning
    pub(crate) fn time_derived_edge(&mut self, edge: &mut Edge) -> PyResult<()> {
        if self.time_off {
            edge.time = None;
        } else if let Err(err) = self.time_edge(edge) {
            edge.time = None;
            self.drop_time(err)?;
        }
        Ok(())
    }

    /// `time_derived_edge()` for a node
    pub(crate) fn time_derived_node(&mut self, node: &mut Node) -> PyResult<()> {
        if self.time_off {
            node.time = None;
        } else if let Err(err) = self.time_node(node) {
            node.time = None;
            self.drop_time(err)?;
        }
        Ok(())
    }

    /// The time of an edge without attributes, on a graph with time
    pub(crate) fn untimed_edge(&self) -> Option<Box<EdgeTime>> {
        self.time.as_ref().map(|config| {
            Box::new(EdgeTime {
                config: config.clone(),
                start: None,
                end: None,
            })
        })
    }

    /// Leave the graph without time for good, warning with `err`, why a time couldn't be read
    fn drop_time(&mut self, err: PyErr) -> PyResult<()> {
        self.remove_time();
        self.time_off = true;
        Python::with_gil(|py| {
            let message = format!(
                "the returned graph has no time, since its times don't fit together: {}",
                err.value(py)
            );
            let message = CString::new(message).unwrap_or_default();
            // Level 2 is the caller of the method, which calls the Rust side directly
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 2)
        })
    }

    /// Check a value being given to the attribute `key` of the edge at `position`, returning
    /// the edge's new time if `key` holds time (and `None` if it doesn't)
    #[allow(clippy::type_complexity)]
    pub(crate) fn edge_time_for_set(
        &mut self,
        py: Python<'_>,
        position: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Option<Box<EdgeTime>>>> {
        if !self.time.as_ref().is_some_and(|c| c.is_edge_attr(key)) {
            return Ok(None);
        }
        let edge = &self.edges[position];
        let (id, carried) = (edge.id, edge.time.clone());
        let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
        let time = self.edge_time(py, id, attrs.as_ref(), carried, Some((key, value)))?;
        Ok(Some(time))
    }

    /// `edge_time_for_set()` for a node
    #[allow(clippy::type_complexity)]
    pub(crate) fn node_time_for_set(
        &mut self,
        py: Python<'_>,
        id: u64,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Option<Box<NodeTime>>>> {
        if !self.time.as_ref().is_some_and(|c| c.is_node_attr(key)) {
            return Ok(None);
        }
        let node = &self.nodes[&id];
        let carried = node.time.clone();
        let attrs = node.attributes.as_ref().map(|a| a.bind(py).clone());
        let time = self.node_time(py, id, attrs.as_ref(), carried, Some((key, value)))?;
        Ok(Some(time))
    }

    /// Check values being given to the attribute `key` of the edges at `positions`, as
    /// `edge_time_for_set()` checks one, but without changing anything, so that a batch of
    /// writes can be checked before any is made
    pub(crate) fn check_edge_times(
        &self,
        py: Python<'_>,
        key: &str,
        positions: &[usize],
        values: &[PyObject],
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref().filter(|c| c.is_edge_attr(key)) else {
            return Ok(());
        };
        let mut scan = Scan::for_config(py, config);
        for (&position, value) in positions.iter().zip(values) {
            let edge = &self.edges[position];
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let set = Some((key, value.bind(py)));
            read_edge(&mut scan, config, edge.id, attrs.as_ref(), set)?;
        }
        Ok(())
    }

    /// `check_edge_times()` for the nodes `ids`
    pub(crate) fn check_node_times(
        &self,
        py: Python<'_>,
        key: &str,
        ids: &[u64],
        values: &[PyObject],
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref().filter(|c| c.is_node_attr(key)) else {
            return Ok(());
        };
        let mut scan = Scan::for_config(py, config);
        for (&id, value) in ids.iter().zip(values) {
            let attrs = self.nodes[&id]
                .attributes
                .as_ref()
                .map(|a| a.bind(py).clone());
            read_node(
                &mut scan,
                config,
                id,
                attrs.as_ref(),
                Some((key, value.bind(py))),
            )?;
        }
        Ok(())
    }

    /// The configuration as a dict: `start`, `end`, `span`, `node_time`, `node_end`, `kind`
    /// (`"datetime"`, `"date"`, `"duration"`, `"int"` or `"float"`) and `tzinfo`
    pub(crate) fn time_config_dict<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(config) = &self.time else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("start", &config.start)?;
        dict.set_item("end", &config.end)?;
        dict.set_item(
            "span",
            if config.transit {
                "transit"
            } else {
                "presence"
            },
        )?;
        dict.set_item("node_time", &config.node_time)?;
        dict.set_item("node_end", &config.node_end)?;
        dict.set_item("kind", config.kind.name())?;
        dict.set_item("tzinfo", config.tzinfo.as_ref().map(|tz| tz.bind(py)))?;
        Ok(Some(dict))
    }

    /// The timed edges, in the order they're stored: their IDs, sources, targets, starts and
    /// ends, as `key_value()` gives them (an end equals the start for an event, and is `None`
    /// for an open span)
    pub(crate) fn timed_edges(&self, py: Python<'_>) -> PyResult<TimedEdges> {
        let kind = self.configured()?.kind;
        let mut out: TimedEdges = Default::default();
        for edge in &self.edges {
            let Some(time) = &edge.time else { continue };
            if time.start.is_none() {
                continue;
            }
            out.0.push(edge.id);
            out.1.push(edge.source);
            out.2.push(edge.target);
            out.3.push(key_value(py, kind, time.start)?);
            out.4.push(key_value(py, kind, time.end)?);
        }
        Ok(out)
    }

    /// The IDs of the edges without time, in increasing order
    pub(crate) fn untimed_edges(&self) -> PyResult<Vec<u64>> {
        self.configured()?;
        let mut ids: Vec<u64> = self
            .edges
            .iter()
            .filter(|e| e.time.as_ref().is_none_or(|t| t.start.is_none()))
            .map(|e| e.id)
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// Each node's lifetime, `(ID, start, end)` in ID order: declared, or else starting at the
    /// node's first edge (a start of `None` is "always", and an end of `None` "still")
    #[allow(clippy::type_complexity)]
    fn lifetimes(&self, py: Python<'_>) -> PyResult<Vec<(u64, Option<i64>, Option<i64>)>> {
        let config = self.configured()?;
        let index = self.time_index();
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let declared = self.nodes[&id].time.as_ref();
            let start = declared
                .and_then(|t| t.start)
                .or_else(|| index.first_start.get(&id).copied());
            let end = declared.and_then(|t| t.end);
            if let (Some(s), Some(e)) = (start, end) {
                if e < s {
                    return Err(node_ends_early(py, config, id, s, e));
                }
            }
            out.push((id, start, end));
        }
        Ok(out)
    }

    /// The lifetimes of `lifetimes()`, as `key_value()` gives them, and the number of nodes
    /// with a declared start
    pub(crate) fn lifetime_values(&self, py: Python<'_>) -> PyResult<Lifetimes> {
        let kind = self.configured()?.kind;
        let mut out: Lifetimes = Default::default();
        for (id, start, end) in self.lifetimes(py)? {
            out.0.push(id);
            out.1.push(key_value(py, kind, start)?);
            out.2.push(key_value(py, kind, end)?);
        }
        out.3 = self
            .nodes
            .values()
            .filter(|n| n.time.as_ref().is_some_and(|t| t.start.is_some()))
            .count();
        Ok(out)
    }

    /// The graph in a window of time from `lo` to `hi`, values of the graph's type or `None`,
    /// with `closed` as in Polars: the edges whose times meet the window, and the nodes that
    /// `nodes` picks (`"active"`, the ends of those edges; `"existing"`, those whose lifetimes
    /// meet the window too; or `"all"`). The view keeps the IDs, labels and attributes, and
    /// the configuration.
    pub(crate) fn view_in_time(
        &self,
        py: Python<'_>,
        lo: Option<&Bound<'_, PyAny>>,
        hi: Option<&Bound<'_, PyAny>>,
        closed: &str,
        nodes: &str,
    ) -> PyResult<Graph> {
        let config = self.configured()?.clone();
        let bounds = Bounds::new(&config, lo, hi, closed)?;
        let positions = self.time_index().positions(&bounds);
        let mut ids: Vec<u64> = match nodes {
            "all" => self.nodes.keys().copied().collect(),
            _ => {
                let mut keep: FxHashSet<u64> = FxHashSet::default();
                if nodes == "existing" {
                    for (id, start, end) in self.lifetimes(py)? {
                        if bounds.meets(start, end) {
                            keep.insert(id);
                        }
                    }
                }
                for &p in &positions {
                    keep.insert(self.edges[p].source);
                    keep.insert(self.edges[p].target);
                }
                keep.into_iter().collect()
            }
        };
        ids.sort_unstable();
        let mut view = Graph::new_rust(self.directed, self.weighted);
        view.time = Some(config);
        for id in ids {
            view.add_node_rust(self.nodes[&id].clone())?;
        }
        for p in positions {
            view.add_edge_rust(self.edges[p].clone())?;
        }
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_keys_sort_as_floats() {
        let xs = [
            f64::NEG_INFINITY,
            -1e300,
            -2.5,
            -1.0,
            -f64::MIN_POSITIVE,
            0.0,
            f64::MIN_POSITIVE,
            1.0,
            1.0 + f64::EPSILON,
            2.5,
            1e300,
            f64::INFINITY,
        ];
        for pair in xs.windows(2) {
            assert!(float_key(pair[0]) < float_key(pair[1]), "{pair:?}");
        }
        for &x in &xs {
            assert_eq!(key_float(float_key(x)), x);
        }
        assert_eq!(float_key(-0.0), float_key(0.0));
        assert_eq!(float_key(1.0) + 1, float_key(1.0 + f64::EPSILON));
    }

    #[test]
    fn integer_bounds_with_fractions() {
        let kind = TimeKind::Int;
        assert_eq!(lower(kind, Val::F(1.5), false), 2);
        assert_eq!(lower(kind, Val::F(1.5), true), 2);
        assert_eq!(lower(kind, Val::F(2.0), true), 3);
        assert_eq!(upper(kind, Val::F(1.5), true), 1);
        assert_eq!(upper(kind, Val::F(1.5), false), 1);
        assert_eq!(upper(kind, Val::I(2), false), 1);
        assert_eq!(lower(kind, Val::F(f64::INFINITY), false), i128::MAX);
    }
}
