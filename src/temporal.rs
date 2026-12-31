//! Time on a graph: the configuration that `Graph.set_time()` records, each edge's and node's
//! time in typed form, the index that views of a window of time search, and the views.
//!
//! Times are stored as `i64` keys that sort as the times do: microseconds since 1970 for
//! datetimes (in UTC for time-zone-aware ones), days since 1970-01-01 for dates, microseconds for
//! durations, the numbers themselves for integers, and for floats their bits, mapped so that the
//! keys sort as the floats do, and for stages (ordinal time) their positions in the order of
//! stages. The attribute dicts keep the values as they were given, so every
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

mod journeys;
mod motifs;
mod sync;

pub(crate) use sync::{EdgeState, NodeKeys, NodeSpans};

pub(crate) use journeys::{JourneyHops, JourneyRows};
pub(crate) use motifs::{CycleRows, MotifRows};

pub(crate) const NO_TIME: &str = "no time is set; call set_time() first";

/// The type of a graph's times
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeKind {
    Datetime,
    Date,
    Duration,
    Int,
    Float,
    /// Stages in a sequence, whose keys are their positions
    Ordinal,
}

impl TimeKind {
    pub fn name(self) -> &'static str {
        match self {
            TimeKind::Datetime => "datetime",
            TimeKind::Date => "date",
            TimeKind::Duration => "duration",
            TimeKind::Int => "int",
            TimeKind::Float => "float",
            TimeKind::Ordinal => "ordinal",
        }
    }
}

/// The stages of ordinal time, in order
#[derive(Debug)]
pub struct Stages {
    pub labels: Vec<String>,
    positions: FxHashMap<String, i64>,
}

impl Stages {
    pub fn new(labels: Vec<String>) -> Stages {
        let positions = labels
            .iter()
            .enumerate()
            .map(|(i, label)| (label.clone(), i as i64))
            .collect();
        Stages { labels, positions }
    }
}

/// The endpoint whose start dates an edge, for `set_time(edge_time_from=)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derive {
    Source,
    Target,
    /// The later of the two starts (the one known, if only one is)
    Later,
}

impl Derive {
    pub fn parse(name: &str) -> PyResult<Derive> {
        match name {
            "source" => Ok(Derive::Source),
            "target" => Ok(Derive::Target),
            "later" => Ok(Derive::Later),
            _ => Err(PyValueError::new_err(format!(
                "edge_time_from= must be 'source', 'target' or 'later', not '{name}'"
            ))),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Derive::Source => "source",
            Derive::Target => "target",
            Derive::Later => "later",
        }
    }
}

/// Whether the given ends of spans and lifetimes include their last moment, so that each is
/// stored one unit past its given end, `set_time(end_inclusive=)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inclusive {
    No,
    /// One day for dates, one for integers and one stage for stages
    Unit,
    /// The data's resolution, in microseconds, for datetimes and durations
    Length(i64),
}

const FLOAT_INCLUSIVE: &str =
    "float times have no unit to add to an end, so their ends can't be inclusive (end_inclusive=)";

impl Inclusive {
    /// What's added to a given end of times of `kind` to store it
    fn unit(self, kind: TimeKind) -> PyResult<i64> {
        match (self, kind) {
            (Inclusive::No, _) => Ok(0),
            (_, TimeKind::Float) => Err(PyValueError::new_err(FLOAT_INCLUSIVE)),
            (Inclusive::Unit, TimeKind::Date | TimeKind::Int | TimeKind::Ordinal) => Ok(1),
            (Inclusive::Unit, _) => Err(PyValueError::new_err(format!(
                "{}s have no unit to add to an inclusive end; give end_inclusive= their \
                 resolution instead, such as '1s' for ends like 23:59:59",
                kind.name()
            ))),
            (Inclusive::Length(us), TimeKind::Datetime | TimeKind::Duration) => Ok(us),
            (Inclusive::Length(us), TimeKind::Date) if us % DAY_US == 0 => Ok(us / DAY_US),
            (Inclusive::Length(_), TimeKind::Date) => Err(PyValueError::new_err(
                "end_inclusive= must be a whole number of days for dates (or True, for one day)",
            )),
            (Inclusive::Length(_), _) => Err(PyValueError::new_err(format!(
                "end_inclusive= is a length of time only for datetimes and durations; give {} \
                 time end_inclusive=True",
                kind.name()
            ))),
        }
    }
}

/// What `set_time()` was given, and the type of the times it found
#[derive(Debug)]
pub struct TimeConfig {
    /// The attribute that holds each edge's start (with `derive`, the time it's given)
    pub start: String,
    pub end: Option<String>,
    pub transit: bool,
    pub node_time: Option<String>,
    pub node_end: Option<String>,
    pub kind: TimeKind,
    /// The time zone of time-zone-aware datetimes (the first one's), or `None`
    pub tzinfo: Option<Py<PyAny>>,
    /// The stages of ordinal time, or `None`
    pub stages: Option<Arc<Stages>>,
    /// The endpoint whose start dates each edge, an event, or `None` when the edges hold their
    /// own times
    pub derive: Option<Derive>,
    /// Whether an edge outside an endpoint's lifetime is an error
    pub raise_violations: bool,
    /// Whether a node with no declared start has existed from the beginning, rather than
    /// starting at its first edge
    pub from_beginning: bool,
    /// Whether the given ends include their last moment
    pub inclusive: Inclusive,
    /// A placeholder end that means a span or lifetime is still open (`9999-12-31`), or `None`
    pub open_end: Option<Py<PyAny>>,
    /// Whether the untimed edges are present at every time, in every view and journey
    pub untimed_always: bool,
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
            stages: self.stages.clone(),
            derive: self.derive,
            raise_violations: self.raise_violations,
            from_beginning: self.from_beginning,
            inclusive: self.inclusive,
            open_end: self.open_end.as_ref().map(|v| v.clone_ref(py)),
            untimed_always: self.untimed_always,
        }
    }

    /// What a stored end is past the given one (set when the configuration is), in keys
    pub(crate) fn end_unit(&self) -> i64 {
        self.inclusive.unit(self.kind).unwrap_or(0)
    }

    /// Whether `key` is one of the attributes that hold the edges' time
    pub(crate) fn is_edge_attr(&self, key: &str) -> bool {
        self.start == key || self.end.as_deref() == Some(key)
    }

    /// Whether `key` is one of the attributes that hold the nodes' lifetimes
    pub(crate) fn is_node_attr(&self, key: &str) -> bool {
        self.node_time.as_deref() == Some(key) || self.node_end.as_deref() == Some(key)
    }
}

/// An edge's time: none (an untimed edge), an event's (`end == start`) or a span's,
/// `[start, end)`, where an end of `None` leaves the span open. Stages are given with inclusive
/// ends, so a span's end key is one past its last stage's position.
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
/// first edge), and an end of `None` means the node still exists. A node that left and came back
/// has `gaps`, the times it was absent, `[start, end)` each, sorted and inside the lifetime; its
/// attributes hold its first start and last end.
#[derive(Clone, Debug)]
pub struct NodeTime {
    pub config: Arc<TimeConfig>,
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub gaps: Vec<(i64, i64)>,
}

/// The gaps of a lifetime that are still inside it once it's `[start, end)`
pub(crate) fn clip_gaps(
    gaps: &[(i64, i64)],
    start: Option<i64>,
    end: Option<i64>,
) -> Vec<(i64, i64)> {
    gaps.iter()
        .copied()
        .filter(|&(gs, ge)| start.is_none_or(|s| s < gs) && end.is_none_or(|e| ge < e))
        .collect()
}

/// Whether an edge with the keys `start` and `end` (as for `outside()`) meets one of a node's
/// gaps, when it was absent
fn in_gap(start: i64, end: Option<i64>, gaps: &[(i64, i64)]) -> bool {
    if end == Some(start) {
        return gaps.iter().any(|&(gs, ge)| gs <= start && start < ge);
    }
    gaps.iter()
        .any(|&(gs, ge)| start < ge && end.is_none_or(|e| e > gs))
}

/// The spans of a lifetime `[start, end)` with `gaps` taken out
fn spans(
    start: Option<i64>,
    end: Option<i64>,
    gaps: &[(i64, i64)],
) -> Vec<(Option<i64>, Option<i64>)> {
    let mut out = Vec::with_capacity(gaps.len() + 1);
    let mut from = start;
    for &(gs, ge) in gaps {
        out.push((from, Some(gs)));
        from = Some(ge);
    }
    out.push((from, end));
    out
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
    Stage,
}

impl Cat {
    fn of(kind: TimeKind) -> Cat {
        match kind {
            TimeKind::Datetime => Cat::Datetime,
            TimeKind::Date => Cat::Date,
            TimeKind::Duration => Cat::Duration,
            TimeKind::Int | TimeKind::Float => Cat::Number,
            TimeKind::Ordinal => Cat::Stage,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Cat::Datetime => "datetime",
            Cat::Date => "date",
            Cat::Duration => "duration",
            Cat::Number => "number",
            Cat::Stage => "stage",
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

/// A datetime, date or timedelta as a number, for a color scale or an opacity to map: the
/// microseconds since the epoch (in UTC, for an aware datetime), the days since it or the
/// microseconds, with the name of its kind. None for a value of another type, or one too large
pub(crate) fn moment(value: &Bound<'_, PyAny>) -> PyResult<Option<(&'static str, f64)>> {
    let found = match classify(value)? {
        Some(found @ (Found::Datetime { .. } | Found::Date | Found::Duration)) => found,
        _ => return Ok(None),
    };
    Ok(match encode(value, found)? {
        Some(Val::I(k)) => Some((found.cat().name(), k as f64)),
        _ => None,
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
    /// The stages, for reading ordinal time
    stages: Option<Arc<Stages>>,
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
            stages: None,
            against: "the times before it",
        }
    }

    /// For `set_time()` with `order=`, the stages in order
    pub fn for_stages(stages: Arc<Stages>) -> Self {
        Scan {
            cat: Some(Cat::Stage),
            stages: Some(stages),
            against: "the times",
            ..Scan::new()
        }
    }

    pub fn for_config(py: Python<'_>, config: &TimeConfig) -> Self {
        Scan {
            cat: Some(Cat::of(config.kind)),
            aware: config.tzinfo.is_some(),
            tzinfo: config.tzinfo.as_ref().map(|tz| tz.clone_ref(py)),
            floats: config.kind == TimeKind::Float,
            stages: config.stages.clone(),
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
            Cat::Stage => TimeKind::Ordinal,
        })
    }

    /// `value`, the attribute `attr` of `whose` (`"edge 3"`), as a time
    fn read(&mut self, value: &Bound<'_, PyAny>, whose: &str, attr: &str) -> PyResult<Val> {
        let py = value.py();
        if let Some(stages) = &self.stages {
            return self.read_stage(stages, value, whose, attr);
        }
        let Some(found) = classify(value)? else {
            // Strings are stages when `set_time()` is given their order
            let hint = if value.is_instance_of::<PyString>() {
                "; for stages in a sequence, give set_time() their order (order=)"
            } else {
                ""
            };
            return Err(PyTypeError::new_err(format!(
                "{whose}'s {} is {}, which isn't a time {}{hint}",
                repr(py, attr)?,
                value.repr()?,
                "(a datetime, date, duration or number)"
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

    /// `read()` for ordinal time: a stage's position
    fn read_stage(
        &self,
        stages: &Stages,
        value: &Bound<'_, PyAny>,
        whose: &str,
        attr: &str,
    ) -> PyResult<Val> {
        let py = value.py();
        if let Ok(label) = value.downcast::<PyString>() {
            return match stages.positions.get(label.to_str()?) {
                Some(&position) => Ok(Val::I(position)),
                None => Err(PyValueError::new_err(format!(
                    "{whose}'s {} is {}, which isn't one of the stages",
                    repr(py, attr)?,
                    value.repr()?
                ))),
            };
        }
        if let Some(found) = classify(value)? {
            return Err(PyValueError::new_err(format!(
                "{whose}'s {} is a {}, but {} are stages",
                repr(py, attr)?,
                found.cat().name(),
                self.against
            )));
        }
        Err(PyTypeError::new_err(format!(
            "{whose}'s {} is {}, which isn't a stage (one of the labels in the order of stages)",
            repr(py, attr)?,
            value.repr()?
        )))
    }
}

/// The last date, `date.max`, as a key
const MAX_DATE: i64 = 2_932_896;
/// The last datetime, `datetime.max`, as a key
const MAX_DATETIME: i64 = 253_402_300_799_999_999;
/// The first date of the year 9000 as a key, from which an end is taken to be a placeholder
const YEAR_9000: i64 = 2_567_655;
const DAY_US: i64 = 86_400_000_000;

/// An end as it's stored, read as a time of `kind`: one unit past an end that includes its
/// last moment (as stages' ends do by default), so that every span is half-open. `value` is
/// the attribute `attr` of `whose`, for the message when there's no time past the end.
fn stored_end(
    config: &TimeConfig,
    kind: TimeKind,
    end: Val,
    (value, whose, attr): (&Bound<'_, PyAny>, &str, &str),
) -> PyResult<Val> {
    let unit = config.inclusive.unit(kind)?;
    let Val::I(i) = end else {
        return Ok(end);
    };
    if unit == 0 {
        return Ok(end);
    }
    let last = match kind {
        TimeKind::Date => MAX_DATE,
        TimeKind::Datetime => MAX_DATETIME,
        _ => i64::MAX,
    };
    if i > last - unit {
        let value = value.repr()?;
        return Err(PyValueError::new_err(format!(
            "{whose}'s {} is {value}, which leaves no time after it for an inclusive end to be \
             stored as; if it means that the span is still open, give set_time() \
             open_end={value}",
            repr(value.py(), attr)?
        )));
    }
    Ok(Val::I(i + unit))
}

/// Whether `value`, a given end, is the placeholder that means the span or lifetime is still open
fn is_open_end(config: &TimeConfig, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    match &config.open_end {
        Some(open) => value.eq(open.bind(value.py())),
        None => Ok(false),
    }
}

/// Check that `open_end=` is a time of the graph's type (or one of its stages)
fn check_open_end(py: Python<'_>, config: &TimeConfig) -> PyResult<()> {
    let Some(open) = &config.open_end else {
        return Ok(());
    };
    let open = open.bind(py);
    if let Some(stages) = &config.stages {
        let label = open.downcast::<PyString>().ok();
        return match label.map(|l| l.to_str().map(|l| stages.positions.contains_key(l))) {
            Some(Ok(true)) => Ok(()),
            Some(Err(err)) => Err(err),
            _ => Err(PyValueError::new_err(format!(
                "open_end={} isn't one of the stages",
                open.repr()?
            ))),
        };
    }
    let kind = Cat::of(config.kind);
    let Some(found) = classify(open)? else {
        return Err(PyTypeError::new_err(format!(
            "open_end={} isn't a time (a datetime, date, duration or number)",
            open.repr()?
        )));
    };
    if found.cat() != kind {
        return Err(PyValueError::new_err(format!(
            "open_end= is a {}, but the graph's times are {}s",
            found.cat().name(),
            kind.name()
        )));
    }
    if let Found::Datetime { aware } = found {
        if aware != config.tzinfo.is_some() {
            let (has, times) = if aware {
                ("has a time zone", "don't")
            } else {
                ("has no time zone", "do")
            };
            return Err(PyValueError::new_err(format!(
                "open_end= {has}, but the graph's times {times}"
            )));
        }
    }
    Ok(())
}

/// Whether a lifetime with these keys ends before it starts (when the given end is before the
/// start, for an end key past an inclusive end)
fn ends_before(config: &TimeConfig, start: i64, end: i64) -> bool {
    end - config.end_unit() < start
}

/// Whether the given end whose stored key is `end` is in the year 9000 or later, and so
/// probably a placeholder for an open span
fn far_end(config: &TimeConfig, end: i64) -> bool {
    let given = end - config.end_unit();
    match config.kind {
        TimeKind::Date => given >= YEAR_9000,
        // In UTC, for time-zone-aware datetimes
        TimeKind::Datetime => given >= YEAR_9000 * DAY_US,
        _ => false,
    }
}

/// Whether an edge with the keys `start` and `end` lies outside a node's declared lifetime,
/// `(start, end)`: an event outside `[start, end)`, or a span not within it (so an open span is
/// outside a lifetime that ends). A start that isn't declared can't be passed, since it's the
/// node's first edge's, or the beginning.
fn outside(start: i64, end: Option<i64>, lifetime: (Option<i64>, Option<i64>)) -> bool {
    if lifetime.0.is_some_and(|s| start < s) {
        return true;
    }
    match lifetime.1 {
        None => false,
        Some(e) if end == Some(start) => start >= e,
        Some(e) => end.is_none_or(|b| b > e),
    }
}

/// The node that dates an edge from `source` to `target` under `derive`, with its start key,
/// given each one's `(ID, declared start)`; `None` if that node has no start. For `Later`,
/// both need one, unless `from_beginning` has a node without one exist from the beginning,
/// so that the other starts later.
fn dating_node(
    derive: Derive,
    from_beginning: bool,
    source: (u64, Option<i64>),
    target: (u64, Option<i64>),
) -> Option<(u64, i64)> {
    let with = |(id, start): (u64, Option<i64>)| start.map(|s| (id, s));
    match derive {
        Derive::Source => with(source),
        Derive::Target => with(target),
        Derive::Later => match (with(source), with(target)) {
            (Some(s), Some(t)) => Some(if t.1 > s.1 { t } else { s }),
            (s, t) if from_beginning => s.or(t),
            _ => None,
        },
    }
}

/// Lifetimes about to be declared, by node ID, which checks read in place of the nodes' own
pub(crate) type Overlay = FxHashMap<u64, (Option<i64>, Option<i64>)>;

/// A span of keys in words, for messages: `"at 3"` for an event, and otherwise `"from 3 until
/// 5"`, `"from 3 on"` or `"until 5"` (`"through"` the last stage, for stages)
fn span_text(
    py: Python<'_>,
    config: &TimeConfig,
    start: Option<i64>,
    end: Option<i64>,
) -> PyResult<String> {
    let shown = |key: i64| -> PyResult<String> {
        Ok(decode(py, config, key)?.bind(py).repr()?.to_string())
    };
    if let (Some(s), true) = (start, end == start) {
        return Ok(format!("at {}", shown(s)?));
    }
    let mut parts = Vec::new();
    if let Some(s) = start {
        parts.push(format!("from {}", shown(s)?));
    }
    match end {
        Some(e) if config.end_unit() > 0 => {
            parts.push(format!("through {}", shown(e - config.end_unit())?))
        }
        Some(e) => parts.push(format!("until {}", shown(e)?)),
        None => parts.push("on".to_string()),
    }
    Ok(parts.join(" "))
}

/// The edge whose time `Graph::edge_time()` reads, for checking it against its ends' lifetimes:
/// a new one with its source and target, or the one stored at a position
#[derive(Clone, Copy)]
pub(crate) enum Check {
    New(u64, u64),
    Stored(usize),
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
    let end_value = get_attr(attrs, end_name, set)?;
    let open = match &end_value {
        Some(value) => is_open_end(config, value)?,
        None => false,
    };
    match end_value {
        Some(end_value) if !open => {
            let end = scan.read(&end_value, &whose, end_name)?;
            if end.lt(start) {
                return Err(PyValueError::new_err(format!(
                    "edge {id} ends ({}) before it starts ({})",
                    end_value.repr()?,
                    start_value.repr()?
                )));
            }
            let kind = scan.kind().unwrap_or(config.kind);
            let end = stored_end(config, kind, end, (&end_value, &whose, end_name))?;
            Ok(Some((start, Some(end))))
        }
        _ if config.transit => Err(PyValueError::new_err(format!(
            "edge {id} has no {}{}; a transit span needs an end",
            repr(start_value.py(), end_name)?,
            if open { " (it's open_end=)" } else { "" }
        ))),
        _ => Ok(Some((start, None))),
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
    let start = match config.node_time.as_deref() {
        Some(name) => match get_attr(attrs, name, set)? {
            Some(value) => Some(scan.read(&value, &whose, name)?),
            None => None,
        },
        None => None,
    };
    let end = match config.node_end.as_deref() {
        Some(name) => match get_attr(attrs, name, set)? {
            Some(value) => node_end(scan, config, &value, &whose, name)?,
            None => None,
        },
        None => None,
    };
    Ok((start, end))
}

/// A node's end from the value of its `node_end=` attribute, as it's stored (`None` for the
/// placeholder of `open_end=`)
fn node_end(
    scan: &mut Scan,
    config: &TimeConfig,
    value: &Bound<'_, PyAny>,
    whose: &str,
    name: &str,
) -> PyResult<Option<Val>> {
    if is_open_end(config, value)? {
        return Ok(None);
    }
    let end = scan.read(value, whose, name)?;
    let kind = scan.kind().unwrap_or(config.kind);
    Ok(Some(stored_end(config, kind, end, (value, whose, name))?))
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
        TimeKind::Ordinal => {
            let label = config
                .stages
                .as_ref()
                .and_then(|stages| stages.labels.get(usize::try_from(key).ok()?));
            match label {
                Some(label) => PyString::new(py, label).into_any().unbind(),
                None => key.into_pyobject(py)?.into_any().unbind(),
            }
        }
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
    /// With `edge_time_from=`, the value each edge's time attribute is given (`None` for an
    /// untimed edge), in the order of the edges; otherwise empty
    dated: Vec<Option<PyObject>>,
    /// Each node's declared lifetime, by ID
    nodes: FxHashMap<u64, (Option<Val>, Option<Val>)>,
    untimed: Vec<u64>,
    n_with_end: usize,
    n_declared: usize,
    n_violations: usize,
}

impl Read {
    /// Check that no node ends before it starts, its start being declared or else its first
    /// edge's (or the beginning)
    fn check_lifetimes(&self, py: Python<'_>, graph: &Graph) -> PyResult<()> {
        if self.config.node_end.is_none() || self.config.from_beginning {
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
                if ends_before(&self.config, s, e) {
                    return Err(node_ends_early(py, &self.config, id, s, e));
                }
            }
        }
        Ok(())
    }

    /// The number of edges outside an endpoint's declared lifetime, raising on the first (in
    /// ID order) with `raise`
    fn count_violations(&self, py: Python<'_>, graph: &Graph, raise: bool) -> PyResult<usize> {
        let kind = self.config.kind;
        let lifetime = |id: u64| {
            self.nodes.get(&id).map_or((None, None), |&(s, e)| {
                (s.map(|v| v.key(kind)), e.map(|v| v.key(kind)))
            })
        };
        let mut found: Vec<(u64, usize)> = Vec::new();
        for (position, (edge, read)) in graph.edges.iter().zip(&self.edges).enumerate() {
            let (Some(start), end) = edge_keys(kind, *read) else {
                continue;
            };
            let ends = [edge.source, edge.target];
            if ends.iter().any(|&id| {
                outside(start, end, lifetime(id))
                    || in_gap(start, end, graph.kept_gaps(id, &self.config))
            }) {
                found.push((edge.id, position));
            }
        }
        if raise {
            if let Some(&(_, position)) = found.iter().min() {
                let edge = &graph.edges[position];
                let (start, end) = edge_keys(kind, self.edges[position]);
                let mut lifetimes = Overlay::default();
                for id in [edge.source, edge.target] {
                    lifetimes.insert(id, lifetime(id));
                }
                let ends = (edge.id, edge.source, edge.target);
                return Err(graph
                    .violation(py, &self.config, ends, start, end, &lifetimes, false)
                    .expect("a violation"));
            }
        }
        Ok(found.len())
    }
}

/// A node's attribute `name`, or `None` if it's missing or `None`
fn node_value<'py>(
    py: Python<'py>,
    node: &Node,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    get_attr(node.attributes.as_ref().map(|a| a.bind(py)), name, None)
}

/// Check that edge `id`'s time attribute, if it has one, is the time `edge_time_from=` dates
/// it with: `value`, the start of `dating`, one of its ends (`None` if it's left untimed)
fn check_dated(
    py: Python<'_>,
    config: &TimeConfig,
    ends: (u64, u64),
    attrs: Option<&Bound<'_, PyDict>>,
    dating: Option<u64>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    match get_attr(attrs, &config.start, None)? {
        Some(given) => check_dated_value(py, config, ends, &given, dating, value),
        None => Ok(()),
    }
}

/// `check_dated()` for the value `given` of the time attribute (being written to it, where
/// `None` is only the value of an untimed edge)
fn check_dated_value(
    py: Python<'_>,
    config: &TimeConfig,
    (id, source): (u64, u64),
    given: &Bound<'_, PyAny>,
    dating: Option<u64>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    if given.is_none() && value.is_none() {
        return Ok(());
    }
    let derive = config.derive.expect("edge_time_from=");
    let node_time = repr(py, config.node_time.as_deref().unwrap_or_default())?;
    let reason = match (dating, value) {
        (Some(node), Some(value)) => {
            if given.eq(value)? {
                return Ok(());
            }
            let role = if node == source { "source" } else { "target" };
            format!("dates it by its {role}'s {node_time} ({})", value.repr()?)
        }
        _ => {
            let whose = match derive {
                Derive::Source => "its source has",
                Derive::Target => "its target has",
                Derive::Later if config.from_beginning => "neither of its ends has",
                Derive::Later => "one of its ends has",
            };
            format!("leaves it untimed, since {whose} no {node_time}")
        }
    };
    Err(PyValueError::new_err(format!(
        "edge {id}'s {} is {}, but edge_time_from='{}' {reason}",
        repr(py, &config.start)?,
        given.repr()?,
        derive.name()
    )))
}

/// The time of an edge that `dating`, a node with its start key, dates under `edge_time_from=`
/// (an event at that start, or untimed for `None`)
fn dated_time(config: &Arc<TimeConfig>, dating: Option<(u64, i64)>) -> Box<EdgeTime> {
    let key = dating.map(|(_, key)| key);
    Box::new(EdgeTime {
        config: config.clone(),
        start: key,
        end: key,
    })
}

/// Give an edge's time attribute `name` the value `edge_time_from=` dates it with, or remove
/// the attribute when it's left untimed
fn write_dated(
    py: Python<'_>,
    edge: &mut Edge,
    name: &str,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    match value {
        Some(value) => edge
            .attributes
            .get_or_insert_with(|| PyDict::new(py).unbind())
            .bind(py)
            .set_item(name, value),
        None => match &edge.attributes {
            Some(attrs) if attrs.bind(py).contains(name)? => attrs.bind(py).del_item(name),
            _ => Ok(()),
        },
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
        gaps: Vec::new(),
    }))
}

/// Check that the floats `scan` may have read can make the graph's times floats, which they
/// can't when ends are inclusive
fn check_floats(config: &TimeConfig, scan: &Scan) -> PyResult<()> {
    let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
    if floats && config.inclusive != Inclusive::No {
        return Err(PyValueError::new_err(FLOAT_INCLUSIVE));
    }
    Ok(())
}

fn same_config(a: &Option<Arc<TimeConfig>>, b: &Option<Arc<TimeConfig>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

fn node_ends_early(py: Python<'_>, config: &TimeConfig, id: u64, start: i64, end: i64) -> PyErr {
    // An inclusive end's key is past it
    let end = end - config.end_unit();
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

/// What `set_time()` is given
pub(crate) struct TimeSpec {
    pub start: String,
    pub end: Option<String>,
    pub transit: bool,
    pub node_time: Option<String>,
    pub node_end: Option<String>,
    /// The stages, for ordinal time
    pub order: Option<Vec<String>>,
    pub derive: Option<Derive>,
    pub raise_violations: bool,
    pub from_beginning: bool,
    /// Whether ends are inclusive, by default only for stages
    pub inclusive: Option<Inclusive>,
    pub open_end: Option<Py<PyAny>>,
    pub untimed_always: bool,
}

/// What `set_time()` found: the untimed edges' IDs (in increasing order), the number of edges
/// with an end, the number of nodes with a declared start, the number of edges outside an
/// endpoint's lifetime, and warnings about the times (see `Graph::time_notes()`)
pub(crate) type TimeCounts = (Vec<u64>, usize, usize, usize, Vec<String>);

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

    /// Read every edge's and node's time under `config` (whose kind is settled by what's read),
    /// with `edge_time_from=` dating each edge from its ends. With `strict`, as for
    /// `set_time()`, an edge whose time attribute isn't the time it's dated with is an error
    /// (unless the graph dated it), and so is a violation, when they raise.
    fn read_times(
        &self,
        py: Python<'_>,
        mut config: TimeConfig,
        mut scan: Scan,
        strict: bool,
    ) -> PyResult<Read> {
        let mut edges = Vec::with_capacity(self.edges.len());
        let (mut untimed, mut n_with_end) = (Vec::new(), 0);
        if config.derive.is_none() {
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
        }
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
                let whose = format!("node {id}");
                if is_start {
                    let val = scan.read(&value, &whose, name)?;
                    nodes.entry(id).or_default().0 = Some(val);
                    n_declared += 1;
                } else if let Some(end) = node_end(&mut scan, &config, &value, &whose, name)? {
                    nodes.entry(id).or_default().1 = Some(end);
                }
            }
        }
        if let Some(kind) = scan.kind() {
            config.kind = kind;
        }
        config.tzinfo = scan.tzinfo.take();
        config.inclusive.unit(config.kind)?;
        check_open_end(py, &config)?;
        let mut dated = Vec::new();
        if let Some(derive) = config.derive {
            let kind = config.kind;
            let node_time = config.node_time.as_deref().expect("node_time=");
            let start_of = |id: u64| (id, nodes.get(&id).and_then(|l| l.0).map(|v| v.key(kind)));
            // Times the graph already dates into the attribute are its own, and dated again
            let own = self
                .time
                .as_ref()
                .is_some_and(|c| c.derive.is_some() && c.start == config.start);
            for edge in &self.edges {
                let dating = dating_node(
                    derive,
                    config.from_beginning,
                    start_of(edge.source),
                    start_of(edge.target),
                );
                let node = dating.map(|(node, _)| node);
                let value = match node {
                    Some(node) => node_value(py, &self.nodes[&node], node_time)?,
                    None => None,
                };
                if strict && !own {
                    let attrs = edge.attributes.as_ref().map(|a| a.bind(py));
                    let ends = (edge.id, edge.source);
                    check_dated(py, &config, ends, attrs, node, value.as_ref())?;
                }
                match node.and_then(|node| nodes[&node].0) {
                    Some(start) => edges.push(Some((start, Some(start)))),
                    None => {
                        untimed.push(edge.id);
                        edges.push(None);
                    }
                }
                dated.push(value.map(Bound::unbind));
            }
        }
        untimed.sort_unstable();
        let mut read = Read {
            config,
            edges,
            dated,
            nodes,
            untimed,
            n_with_end,
            n_declared,
            n_violations: 0,
        };
        read.check_lifetimes(py, self)?;
        let raise = strict && read.config.raise_violations;
        read.n_violations = read.count_violations(py, self, raise)?;
        Ok(read)
    }

    /// Store times read by `read_times()`
    fn store_times(&mut self, py: Python<'_>, read: Read) -> PyResult<()> {
        let config = Arc::new(read.config);
        let kind = config.kind;
        for (edge, value) in self.edges.iter_mut().zip(&read.dated) {
            write_dated(py, edge, &config.start, value.as_ref().map(|v| v.bind(py)))?;
        }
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
            let (start, end) = (start.map(|v| v.key(kind)), end.map(|v| v.key(kind)));
            // Gaps aren't in the attributes, and are kept while the lifetimes are read from the
            // same attributes, as the same type
            let gaps = match &node.time {
                Some(old)
                    if old.config.kind == kind
                        && old.config.node_time == config.node_time
                        && old.config.node_end == config.node_end =>
                {
                    clip_gaps(&old.gaps, start, end)
                }
                _ => Vec::new(),
            };
            node.time = Some(Box::new(NodeTime {
                config: config.clone(),
                start,
                end,
                gaps,
            }));
        }
        self.time = Some(config);
        self.time_off = false;
        self.time_index.take();
        Ok(())
    }

    /// Record the time configuration, reading and checking every edge's and node's time. The
    /// times are stages when `order` gives them, and otherwise of the type found. With
    /// `require_timed`, a graph with no timed edge is an error.
    pub(crate) fn set_time_config(
        &mut self,
        py: Python<'_>,
        spec: TimeSpec,
        require_timed: bool,
    ) -> PyResult<TimeCounts> {
        let stages = spec.order.map(|labels| Arc::new(Stages::new(labels)));
        let scan = match &stages {
            Some(stages) => Scan::for_stages(stages.clone()),
            None => Scan::new(),
        };
        let inclusive = spec.inclusive.unwrap_or(match stages {
            Some(_) => Inclusive::Unit,
            None => Inclusive::No,
        });
        let config = TimeConfig {
            start: spec.start,
            end: spec.end,
            transit: spec.transit,
            node_time: spec.node_time,
            node_end: spec.node_end,
            // Settled by what's read, except for stages
            kind: if stages.is_some() {
                TimeKind::Ordinal
            } else {
                TimeKind::Int
            },
            tzinfo: None,
            stages,
            derive: spec.derive,
            raise_violations: spec.raise_violations,
            from_beginning: spec.from_beginning,
            inclusive,
            open_end: spec.open_end,
            untimed_always: spec.untimed_always,
        };
        let read = self.read_times(py, config, scan, true)?;
        if require_timed && read.untimed.len() == self.edges.len() {
            let config = &read.config;
            let message = match (config.derive, config.node_time.as_deref()) {
                (Some(derive), Some(node_time)) => {
                    let whose = match derive {
                        Derive::Source => "has a source with",
                        Derive::Target => "has a target with",
                        Derive::Later if config.from_beginning => "has an end with",
                        Derive::Later => "has both ends with",
                    };
                    format!("no edge {whose} the attribute {}", repr(py, node_time)?)
                }
                _ => format!("no edge has the attribute {}", repr(py, &config.start)?),
            };
            return Err(PyValueError::new_err(message));
        }
        let (untimed, n_with_end) = (read.untimed.clone(), read.n_with_end);
        let (n_declared, n_violations) = (read.n_declared, read.n_violations);
        self.store_times(py, read)?;
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let notes = self.time_notes(py, 0, &ids, false)?;
        Ok((untimed, n_with_end, n_declared, n_violations, notes))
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
        let read = self.read_times(py, config.with_kind(py, config.kind), scan, false)?;
        self.store_times(py, read)
    }

    /// The graph's configuration once `scan` has read a value: with float times if it read a
    /// float and the times have been integers, whose keys are then converted
    fn settle_kind(&mut self, py: Python<'_>, scan: &Scan) -> PyResult<Arc<TimeConfig>> {
        let config = self.time.clone().expect("a time configuration");
        if config.kind != TimeKind::Int || scan.kind() != Some(TimeKind::Float) {
            return Ok(config);
        }
        check_floats(&config, scan)?;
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
                for gap in &mut time.gaps {
                    *gap = (float_key(gap.0 as f64), float_key(gap.1 as f64));
                }
            }
        }
        self.time = Some(floats.clone());
        self.time_index.take();
        Ok(floats)
    }

    /// The time of an edge about to be stored with ID `id`, under the graph's configuration:
    /// the time it carries (`carried`) if that was read under it, or else read from `attrs`,
    /// with `set` (an attribute being given a value) in place of the dict's value. A graph
    /// with no configuration takes the carried time's. With `check`, a time it reads is
    /// checked against the edge's ends' lifetimes, when violations raise.
    pub(crate) fn edge_time<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
        attrs: Option<&Bound<'py, PyDict>>,
        carried: Option<Box<EdgeTime>>,
        set: Override<'_, 'py>,
        check: Option<Check>,
    ) -> PyResult<Option<Box<EdgeTime>>> {
        let Some(config) = self.config_for(py, carried.as_ref().map(|t| &t.config))? else {
            return Ok(None);
        };
        if let Some(time) = carried {
            if set.is_none() && Arc::ptr_eq(&time.config, &config) {
                return Ok(Some(time));
            }
        }
        let mut scan = Scan::for_config(py, &config);
        let read = read_edge(&mut scan, &config, id, attrs, set)?;
        // Checked before a float makes the graph's times floats
        if let Some(check) = check.filter(|_| config.raise_violations) {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let keys = edge_keys(if floats { TimeKind::Float } else { config.kind }, read);
            match check {
                Check::New(source, target) => {
                    self.check_new_edge(py, (id, source, target), keys, floats)?
                }
                Check::Stored(position) => self.check_edge_change(py, position, keys, floats)?,
            }
        }
        let config = self.settle_kind(py, &scan)?;
        let (start, end) = edge_keys(config.kind, read);
        Ok(Some(Box::new(EdgeTime { config, start, end })))
    }

    /// The time of a node about to be stored, as `edge_time()` gives an edge's, with `check`
    /// checking the node's edges against its new lifetime
    pub(crate) fn node_time<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
        attrs: Option<&Bound<'py, PyDict>>,
        carried: Option<Box<NodeTime>>,
        set: Override<'_, 'py>,
        check: bool,
    ) -> PyResult<Option<Box<NodeTime>>> {
        let Some(config) = self.config_for(py, carried.as_ref().map(|t| &t.config))? else {
            return Ok(None);
        };
        if let Some(time) = &carried {
            if set.is_none() && Arc::ptr_eq(&time.config, &config) {
                return Ok(carried);
            }
        }
        // Gaps aren't in the attributes, so a node keeps its own while its lifetime is read the
        // same way
        let gaps = match carried {
            Some(time)
                if time.config.kind == config.kind
                    && time.config.node_time == config.node_time
                    && time.config.node_end == config.node_end =>
            {
                time.gaps
            }
            _ => Vec::new(),
        };
        let mut scan = Scan::for_config(py, &config);
        let (start, end) = read_node(&mut scan, &config, id, attrs, set)?;
        if check && config.raise_violations {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let kind = if floats { TimeKind::Float } else { config.kind };
            let keys = (start.map(|v| v.key(kind)), end.map(|v| v.key(kind)));
            let nodes = Overlay::from_iter([(id, keys)]);
            self.check_changes(py, &nodes, &FxHashMap::default(), floats)?;
        }
        let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
        let config = self.settle_kind(py, &scan)?;
        let kind = config.kind;
        let (start, end) = (start.map(|v| v.key(kind)), end.map(|v| v.key(kind)));
        let gaps: Vec<(i64, i64)> = match floats {
            true => gaps
                .into_iter()
                .map(|(s, e)| (float_key(s as f64), float_key(e as f64)))
                .collect(),
            false => gaps,
        };
        Ok(Some(Box::new(NodeTime {
            config,
            start,
            end,
            gaps: clip_gaps(&gaps, start, end),
        })))
    }

    /// The configuration of a graph about to store an edge or node that carries the
    /// configuration `carried`, which a graph without one takes; `None` if it's without time
    fn config_for(
        &mut self,
        py: Python<'_>,
        carried: Option<&Arc<TimeConfig>>,
    ) -> PyResult<Option<Arc<TimeConfig>>> {
        if self.time_off {
            return Ok(None);
        }
        if self.time.is_none() {
            match carried {
                None => return Ok(None),
                Some(config) => self.adopt_time(py, &config.clone())?,
            }
        }
        Ok(self.time.clone())
    }

    /// Give `edge` its time for being stored, as `edge_time()` does, raising if it's wrong (or,
    /// when they raise, outside an end's lifetime). An edge that carries a time comes from a
    /// graph, by way of a method that builds one, and is taken as `time_derived_edge()` takes
    /// an edge, except that a time that can't be read is still an error.
    pub(crate) fn time_edge(&mut self, edge: &mut Edge) -> PyResult<()> {
        self.give_edge_time(edge, true)
    }

    /// `time_edge()`, or with `strict` false, its lenient form for `time_derived_edge()`, where
    /// a time attribute that disagrees with the time `edge_time_from=` dates the edge with is
    /// replaced, and violations aren't checked
    fn give_edge_time(&mut self, edge: &mut Edge, strict: bool) -> PyResult<()> {
        if self.time.is_none() && edge.time.is_none() {
            return Ok(());
        }
        let strict = strict && edge.time.is_none();
        Python::with_gil(|py| {
            let carried = edge.time.take();
            let Some(config) = self.config_for(py, carried.as_ref().map(|t| &t.config))? else {
                return Ok(());
            };
            if config.derive.is_some() {
                return self.date_edge(py, &config, edge, strict);
            }
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let check = strict.then_some(Check::New(edge.source, edge.target));
            edge.time = self.edge_time(py, edge.id, attrs.as_ref(), carried, None, check)?;
            Ok(())
        })
    }

    /// Give `edge` the time `edge_time_from=` dates it with, from its ends' starts, writing it
    /// to its time attribute; with `strict`, a time attribute the edge already has must be
    /// that time, and violations are checked when they raise
    fn date_edge(
        &self,
        py: Python<'_>,
        config: &Arc<TimeConfig>,
        edge: &mut Edge,
        strict: bool,
    ) -> PyResult<()> {
        let (dating, value) = self.dated(py, config, edge.source, edge.target)?;
        let node = dating.map(|(node, _)| node);
        if strict {
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let ends = (edge.id, edge.source);
            check_dated(py, config, ends, attrs.as_ref(), node, value.as_ref())?;
            // The dict may be the caller's, so the time is written to a copy
            if let Some(attrs) = attrs {
                edge.attributes = Some(attrs.copy()?.unbind());
            }
        }
        let time = dated_time(config, dating);
        if strict {
            self.check_new_edge(
                py,
                (edge.id, edge.source, edge.target),
                (time.start, time.end),
                false,
            )?;
        }
        edge.time = Some(time);
        write_dated(py, edge, &config.start, value.as_ref())
    }

    /// The node that dates an edge from `source` to `target` under `edge_time_from=`, with its
    /// start key, and its start, the value of the edge's time attribute (`None`s if the edge
    /// is left untimed)
    #[allow(clippy::type_complexity)]
    fn dated<'py>(
        &self,
        py: Python<'py>,
        config: &TimeConfig,
        source: u64,
        target: u64,
    ) -> PyResult<(Option<(u64, i64)>, Option<Bound<'py, PyAny>>)> {
        let dating = self.dating(config, source, target, &Overlay::default());
        let node_time = config.node_time.as_deref().expect("node_time=");
        let value = match dating {
            Some((node, _)) => node_value(py, &self.nodes[&node], node_time)?,
            None => None,
        };
        Ok((dating, value))
    }

    /// The node that dates an edge from `source` to `target` under `edge_time_from=`, with its
    /// start key, its start being the one `overlay` gives it, if any
    fn dating(
        &self,
        config: &TimeConfig,
        source: u64,
        target: u64,
        overlay: &Overlay,
    ) -> Option<(u64, i64)> {
        let start_of = |id: u64| (id, self.declared(id, overlay).0);
        dating_node(
            config.derive?,
            config.from_beginning,
            start_of(source),
            start_of(target),
        )
    }

    /// Node `id`'s declared lifetime, or the one `overlay` gives it
    fn declared(&self, id: u64, overlay: &Overlay) -> (Option<i64>, Option<i64>) {
        if let Some(&lifetime) = overlay.get(&id) {
            return lifetime;
        }
        let time = self.nodes.get(&id).and_then(|n| n.time.as_ref());
        time.map_or((None, None), |t| (t.start, t.end))
    }

    /// Node `id`'s gaps, as keys of floats with `floats`
    pub(crate) fn gaps(&self, id: u64, floats: bool) -> Vec<(i64, i64)> {
        let Some(time) = self.nodes.get(&id).and_then(|n| n.time.as_ref()) else {
            return Vec::new();
        };
        match floats {
            true => time
                .gaps
                .iter()
                .map(|&(s, e)| (float_key(s as f64), float_key(e as f64)))
                .collect(),
            false => time.gaps.clone(),
        }
    }

    /// The gaps node `id` keeps when its lifetime is read under `config`, which are those it
    /// has if it was read from the same attributes, as the same type
    pub(crate) fn kept_gaps(&self, id: u64, config: &TimeConfig) -> &[(i64, i64)] {
        match self.nodes.get(&id).and_then(|n| n.time.as_ref()) {
            Some(time)
                if time.config.kind == config.kind
                    && time.config.node_time == config.node_time
                    && time.config.node_end == config.node_end =>
            {
                &time.gaps
            }
            _ => &[],
        }
    }

    /// The error for edge `(ID, source, target)`, with the keys `start` and `end`, outside the
    /// lifetime of one of its ends (the one `overlay` gives, or else its declared one) or in
    /// one of its gaps (as keys of floats with `floats`); `None` if it's in both
    #[allow(clippy::too_many_arguments)]
    fn violation(
        &self,
        py: Python<'_>,
        config: &TimeConfig,
        (id, source, target): (u64, u64, u64),
        start: Option<i64>,
        end: Option<i64>,
        overlay: &Overlay,
        floats: bool,
    ) -> Option<PyErr> {
        let start = start?;
        let ends = [("source", source), ("target", target)];
        let (role, node) = ends.into_iter().find(|&(_, node)| {
            outside(start, end, self.declared(node, overlay))
                || in_gap(start, end, &self.gaps(node, floats))
        })?;
        let lifetime = self.declared(node, overlay);
        let gaps = self.gaps(node, floats);
        let message = (|| -> PyResult<String> {
            let mut shown = Vec::new();
            for (s, e) in spans(lifetime.0, lifetime.1, &gaps) {
                shown.push(span_text(py, config, s, e)?);
            }
            Ok(format!(
                "edge {} ({}) is outside the lifetime of its {role}, node {node} ({}), and \
                 violations='raise' doesn't allow that",
                id,
                span_text(py, config, Some(start), end)?,
                shown.join(", then ")
            ))
        })();
        Some(match message {
            Ok(message) => PyValueError::new_err(message),
            Err(err) => err,
        })
    }

    /// When violations raise, check an edge about to be stored, `(ID, source, target)`, with
    /// the keys `(start, end)`, against its ends' lifetimes (`floats` as for `check_changes()`)
    fn check_new_edge(
        &self,
        py: Python<'_>,
        ends: (u64, u64, u64),
        (start, end): (Option<i64>, Option<i64>),
        floats: bool,
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref().filter(|c| c.raise_violations) else {
            return Ok(());
        };
        let convert = |key: Option<i64>| match floats {
            true => key.map(|k| float_key(k as f64)),
            false => key,
        };
        let mut lifetimes = Overlay::default();
        for id in [ends.1, ends.2] {
            let (s, e) = self.declared(id, &Overlay::default());
            lifetimes.insert(id, (convert(s), convert(e)));
        }
        let shown = match floats {
            true => &config.with_kind(py, TimeKind::Float),
            false => &**config,
        };
        match self.violation(py, shown, ends, start, end, &lifetimes, floats) {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// `check_new_edge()` for the edge at `position`, about to be given the keys `keys`
    fn check_edge_change(
        &self,
        py: Python<'_>,
        position: usize,
        keys: (Option<i64>, Option<i64>),
        floats: bool,
    ) -> PyResult<()> {
        let edges = FxHashMap::from_iter([(position, keys)]);
        self.check_changes(py, &Overlay::default(), &edges, floats)
    }

    /// When violations raise, check the edges that changes would affect against their ends'
    /// lifetimes: `nodes` gives some nodes' new lifetimes, and `edges` some edges' new times,
    /// by position. With `floats`, their keys are floats' while the graph's are integers'.
    pub(crate) fn check_changes(
        &self,
        py: Python<'_>,
        nodes: &Overlay,
        edges: &FxHashMap<usize, (Option<i64>, Option<i64>)>,
        floats: bool,
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref().filter(|c| c.raise_violations) else {
            return Ok(());
        };
        let convert = |key: Option<i64>| match floats {
            true => key.map(|k| float_key(k as f64)),
            false => key,
        };
        let mut positions: Vec<usize> = edges.keys().copied().collect();
        for &id in nodes.keys() {
            positions.extend(self.incident_positions(id));
        }
        positions.sort_unstable();
        positions.dedup();
        // Every lifetime involved, in the keys of the changes
        let mut lifetimes = nodes.clone();
        for &position in &positions {
            let edge = &self.edges[position];
            for id in [edge.source, edge.target] {
                lifetimes.entry(id).or_insert_with(|| {
                    let (s, e) = self.declared(id, &Overlay::default());
                    (convert(s), convert(e))
                });
            }
        }
        let shown = match floats {
            true => &config.with_kind(py, TimeKind::Float),
            false => &**config,
        };
        let mut found = Vec::new();
        for position in positions {
            let edge = &self.edges[position];
            let (start, end) = match (edges.get(&position), config.derive) {
                (Some(&time), _) => time,
                (None, Some(_)) => {
                    let key = self.dating(config, edge.source, edge.target, &lifetimes);
                    (key.map(|(_, k)| k), key.map(|(_, k)| k))
                }
                (None, None) => match &edge.time {
                    Some(time) => (convert(time.start), convert(time.end)),
                    None => (None, None),
                },
            };
            let ends = (edge.id, edge.source, edge.target);
            let found_here = self.violation(py, shown, ends, start, end, &lifetimes, floats);
            if let Some(err) = found_here {
                found.push((edge.id, err));
            }
        }
        // The first in ID order
        match found.into_iter().min_by_key(|(id, _)| *id) {
            Some((_, err)) => Err(err),
            None => Ok(()),
        }
    }

    /// After node `id`'s start changed, give each of its edges the time `edge_time_from=`
    /// dates it with now
    pub(crate) fn redate_edges(&mut self, py: Python<'_>, id: u64) -> PyResult<()> {
        let Some(config) = self.time.clone().filter(|c| c.derive.is_some()) else {
            return Ok(());
        };
        let mut changes = Vec::new();
        for position in self.incident_positions(id) {
            let edge = &self.edges[position];
            changes.push((position, self.dated(py, &config, edge.source, edge.target)?));
        }
        for (position, (dating, value)) in changes {
            let edge = &mut self.edges[position];
            edge.time = Some(dated_time(&config, dating));
            write_dated(py, edge, &config.start, value.as_ref())?;
        }
        self.time_index.take();
        Ok(())
    }

    /// Warnings about the times of the edges stored from position `edges_from` on and of the
    /// nodes `nodes`: ends in the year 9000 or later, which are almost always placeholders for
    /// open spans, and with `range`, numbers far outside the range of the edges before them,
    /// which suggest a different unit (seconds against milliseconds)
    pub(crate) fn time_notes(
        &self,
        py: Python<'_>,
        edges_from: usize,
        nodes: &[u64],
        range: bool,
    ) -> PyResult<Vec<String>> {
        let Some(config) = self.time.as_ref() else {
            return Ok(Vec::new());
        };
        let mut notes = Vec::new();
        let new_edges = &self.edges[edges_from.min(self.edges.len())..];
        let far = |end: Option<i64>| end.is_some_and(|e| far_end(config, e));
        let far_edges: Vec<&Edge> = new_edges
            .iter()
            .filter(|e| e.time.as_ref().is_some_and(|t| !t.is_event() && far(t.end)))
            .collect();
        if let (Some(edge), Some(name)) = (far_edges.first(), config.end.as_deref()) {
            let n = far_edges.len();
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py));
            let value = get_attr(attrs, name, None)?.map(|v| v.repr()).transpose()?;
            let value = value.map(|v| v.to_string()).unwrap_or_default();
            notes.push(format!(
                "{n} edge{} {} in the year 9000 or later (edge {}'s {} is {value}), which is \
                 almost never a real time; if such an end means that the span is still open, \
                 give set_time() open_end={value}",
                if n == 1 { "" } else { "s" },
                if n == 1 { "ends" } else { "end" },
                edge.id,
                repr(py, name)?
            ));
        }
        let far_nodes: Vec<u64> = nodes
            .iter()
            .copied()
            .filter(|id| {
                let time = self.nodes.get(id).and_then(|n| n.time.as_ref());
                time.is_some_and(|t| far(t.end))
            })
            .collect();
        if let (Some(&id), Some(name)) = (far_nodes.first(), config.node_end.as_deref()) {
            let n = far_nodes.len();
            let value = node_value(py, &self.nodes[&id], name)?
                .map(|v| v.repr())
                .transpose()?;
            let value = value.map(|v| v.to_string()).unwrap_or_default();
            notes.push(format!(
                "{n} node{} lifetime{} {} in the year 9000 or later (node {id}'s {} is {value}), \
                 which is almost never a real time; if such an end means that the node still \
                 exists, give set_time() open_end={value}",
                if n == 1 { "'s" } else { "s'" },
                if n == 1 { "" } else { "s" },
                if n == 1 { "ends" } else { "end" },
                repr(py, name)?
            ));
        }
        if range && matches!(config.kind, TimeKind::Int | TimeKind::Float) {
            if let Some(note) = self.range_note(config, edges_from) {
                notes.push(note);
            }
        }
        Ok(notes)
    }

    /// A warning if the times of the edges from position `edges_from` on lie outside the range
    /// of the edges before them by more than 100 times its length, as numbers of another unit
    /// would (a backfill of the year before is outside by about its length)
    fn range_note(&self, config: &TimeConfig, edges_from: usize) -> Option<String> {
        // Keys sort as the times do, for floats too
        let range = |edges: &[Edge]| {
            let keys = edges
                .iter()
                .filter_map(|e| e.time.as_ref())
                .flat_map(|t| [t.start, t.end].into_iter().flatten());
            keys.fold(None, |range: Option<(i64, i64)>, k| {
                Some(range.map_or((k, k), |(lo, hi)| (lo.min(k), hi.max(k))))
            })
        };
        let edges_from = edges_from.min(self.edges.len());
        let (lo, hi) = range(&self.edges[..edges_from])?;
        let (new_lo, new_hi) = range(&self.edges[edges_from..])?;
        let float = config.kind == TimeKind::Float;
        let value = |key: i64| if float { key_float(key) } else { key as f64 };
        let length = value(hi) - value(lo);
        let outside = (value(lo) - value(new_lo)).max(value(new_hi) - value(hi));
        if length <= 0.0 || outside <= 100.0 * length {
            return None;
        }
        let shown = |key: i64| {
            if float {
                format!("{:?}", key_float(key))
            } else {
                key.to_string()
            }
        };
        Some(format!(
            "the new edges' times ({} to {}) lie outside the range of the graph's ({} to {}) by \
             more than 100 times its length, as times in a different unit would (seconds \
             against milliseconds, say)",
            shown(new_lo),
            shown(new_hi),
            shown(lo),
            shown(hi)
        ))
    }

    /// The edges outside an end's declared lifetime, as `(edge ID, ends)` in ID order, where
    /// `ends` is 1 for the source, 2 for the target and 3 for both
    pub(crate) fn violations(&self) -> PyResult<Vec<(u64, u8)>> {
        self.configured()?;
        let none = Overlay::default();
        let mut out = Vec::new();
        for edge in &self.edges {
            let Some((start, end)) = edge.time.as_ref().and_then(|t| Some((t.start?, t.end)))
            else {
                continue;
            };
            let mut ends = 0;
            let away = |id: u64| {
                let gaps = self.nodes.get(&id).and_then(|n| n.time.as_ref());
                outside(start, end, self.declared(id, &none))
                    || gaps.is_some_and(|t| in_gap(start, end, &t.gaps))
            };
            if away(edge.source) {
                ends |= 1;
            }
            if away(edge.target) {
                ends |= 2;
            }
            if ends != 0 {
                out.push((edge.id, ends));
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// Give `node` its time for being stored, as `node_time()` does, raising if it's wrong
    pub(crate) fn time_node(&mut self, node: &mut Node) -> PyResult<()> {
        if self.time.is_none() && node.time.is_none() {
            return Ok(());
        }
        Python::with_gil(|py| {
            let attrs = node.attributes.as_ref().map(|a| a.bind(py).clone());
            let carried = node.time.take();
            node.time = self.node_time(py, node.id, attrs.as_ref(), carried, None, false)?;
            Ok(())
        })
    }

    /// Give each of `edges`, about to be stored with their IDs, its time, as `time_edge()`
    /// does, before any is stored, so that one that's wrong leaves the graph as it was
    pub(crate) fn time_edges(&mut self, edges: &mut [Edge]) -> PyResult<()> {
        if self.time.is_none() {
            return Ok(());
        }
        loop {
            let before = self.time.clone();
            for edge in edges.iter_mut() {
                self.time_edge(edge)?;
            }
            // A float part way through makes the times floats, so the edges before it are
            // read again
            if same_config(&before, &self.time) {
                return Ok(());
            }
        }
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
                node.time = self.node_time(py, node.id, attrs.as_ref(), carried, None, false)?;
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
        } else if let Err(err) = self.give_edge_time(edge, false) {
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
            let level = crate::utils::user_stacklevel(py);
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, level)
        })
    }

    /// Check a value being given to the attribute `key` of the edge at `position`, returning
    /// the edge's new time if `key` holds time (and `None` if it doesn't). With
    /// `edge_time_from=`, the time attribute can only be given the value it has.
    #[allow(clippy::type_complexity)]
    pub(crate) fn edge_time_for_set(
        &mut self,
        py: Python<'_>,
        position: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Option<Box<EdgeTime>>>> {
        let Some(config) = self.time.clone().filter(|c| c.is_edge_attr(key)) else {
            return Ok(None);
        };
        let edge = &self.edges[position];
        if config.derive.is_some() {
            self.check_dated_write(py, &config, edge, value)?;
            return Ok(Some(edge.time.clone()));
        }
        let (id, carried) = (edge.id, edge.time.clone());
        let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
        let set = Some((key, value));
        let check = Some(Check::Stored(position));
        let time = self.edge_time(py, id, attrs.as_ref(), carried, set, check)?;
        Ok(Some(time))
    }

    /// Check `value`, being written to `edge`'s time attribute under `edge_time_from=`, is the
    /// value the attribute has
    fn check_dated_write(
        &self,
        py: Python<'_>,
        config: &TimeConfig,
        edge: &Edge,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (dating, dated) = self.dated(py, config, edge.source, edge.target)?;
        let node = dating.map(|(node, _)| node);
        let ends = (edge.id, edge.source);
        check_dated_value(py, config, ends, value, node, dated.as_ref())
    }

    /// `edge_time_for_set()` for a node, checking the node's edges against its new lifetime
    /// with `check`
    #[allow(clippy::type_complexity)]
    pub(crate) fn node_time_for_set(
        &mut self,
        py: Python<'_>,
        id: u64,
        key: &str,
        value: &Bound<'_, PyAny>,
        check: bool,
    ) -> PyResult<Option<Option<Box<NodeTime>>>> {
        if !self.time.as_ref().is_some_and(|c| c.is_node_attr(key)) {
            return Ok(None);
        }
        let node = &self.nodes[&id];
        let carried = node.time.clone();
        let attrs = node.attributes.as_ref().map(|a| a.bind(py).clone());
        let set = Some((key, value));
        let time = self.node_time(py, id, attrs.as_ref(), carried, set, check)?;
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
        if config.derive.is_some() {
            for (&position, value) in positions.iter().zip(values) {
                self.check_dated_write(py, config, &self.edges[position], value.bind(py))?;
            }
            return Ok(());
        }
        let mut scan = Scan::for_config(py, config);
        let mut reads = Vec::with_capacity(positions.len());
        for (&position, value) in positions.iter().zip(values) {
            let edge = &self.edges[position];
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let set = Some((key, value.bind(py)));
            reads.push(read_edge(&mut scan, config, edge.id, attrs.as_ref(), set)?);
        }
        check_floats(config, &scan)?;
        if config.raise_violations {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let kind = if floats { TimeKind::Float } else { config.kind };
            // The last write to an edge is the one that stays
            let edges = positions
                .iter()
                .zip(reads)
                .map(|(&position, read)| (position, edge_keys(kind, read)))
                .collect();
            self.check_changes(py, &Overlay::default(), &edges, floats)?;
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
        let mut reads = Vec::with_capacity(ids.len());
        for (&id, value) in ids.iter().zip(values) {
            let attrs = self.nodes[&id]
                .attributes
                .as_ref()
                .map(|a| a.bind(py).clone());
            let set = Some((key, value.bind(py)));
            reads.push(read_node(&mut scan, config, id, attrs.as_ref(), set)?);
        }
        check_floats(config, &scan)?;
        if config.raise_violations {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let kind = if floats { TimeKind::Float } else { config.kind };
            let nodes = ids
                .iter()
                .zip(reads)
                .map(|(&id, (s, e))| (id, (s.map(|v| v.key(kind)), e.map(|v| v.key(kind)))))
                .collect();
            self.check_changes(py, &nodes, &FxHashMap::default(), floats)?;
        }
        Ok(())
    }

    /// Check the edges at `positions` can be given the attributes `merged` (each edge's
    /// attributes with its edits in place), as `check_edge_times()` checks one attribute, but
    /// reading each edge's time from all its new values at once, so that an edit can move a
    /// span (its start past its old end, say). `changed` holds the names each edit writes.
    pub(crate) fn check_edge_edits(
        &self,
        py: Python<'_>,
        positions: &[usize],
        merged: &[Bound<'_, PyDict>],
        changed: &[Vec<String>],
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref() else {
            return Ok(());
        };
        let mut scan = Scan::for_config(py, config);
        let mut edges = FxHashMap::default();
        for ((&position, attrs), keys) in positions.iter().zip(merged).zip(changed) {
            if !keys.iter().any(|k| config.is_edge_attr(k)) {
                continue;
            }
            let edge = &self.edges[position];
            if config.derive.is_some() {
                for key in keys.iter().filter(|k| config.is_edge_attr(k)) {
                    let value = attrs.get_item(key)?.expect("an edited attribute");
                    self.check_dated_write(py, config, edge, &value)?;
                }
                continue;
            }
            let read = read_edge(&mut scan, config, edge.id, Some(attrs), None)?;
            edges.insert(position, read);
        }
        check_floats(config, &scan)?;
        if config.raise_violations && !edges.is_empty() {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let kind = if floats { TimeKind::Float } else { config.kind };
            let edges = edges
                .into_iter()
                .map(|(position, read)| (position, edge_keys(kind, read)))
                .collect();
            self.check_changes(py, &Overlay::default(), &edges, floats)?;
        }
        Ok(())
    }

    /// `check_edge_edits()` for the nodes `ids`
    pub(crate) fn check_node_edits(
        &self,
        py: Python<'_>,
        ids: &[u64],
        merged: &[Bound<'_, PyDict>],
        changed: &[Vec<String>],
    ) -> PyResult<()> {
        let Some(config) = self.time.as_ref() else {
            return Ok(());
        };
        let mut scan = Scan::for_config(py, config);
        let mut reads = Vec::new();
        for ((&id, attrs), keys) in ids.iter().zip(merged).zip(changed) {
            if keys.iter().any(|k| config.is_node_attr(k)) {
                reads.push((id, read_node(&mut scan, config, id, Some(attrs), None)?));
            }
        }
        check_floats(config, &scan)?;
        if config.raise_violations && !reads.is_empty() {
            let floats = config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float);
            let kind = if floats { TimeKind::Float } else { config.kind };
            let nodes = reads
                .into_iter()
                .map(|(id, (s, e))| (id, (s.map(|v| v.key(kind)), e.map(|v| v.key(kind)))))
                .collect();
            self.check_changes(py, &nodes, &FxHashMap::default(), floats)?;
        }
        Ok(())
    }

    /// After the attribute `key` of node `id` is written, give its edges the times
    /// `edge_time_from=` dates them with, if `key` is its start
    pub(crate) fn after_node_write(&mut self, py: Python<'_>, id: u64, key: &str) -> PyResult<()> {
        let derived = self
            .time
            .as_ref()
            .is_some_and(|c| c.derive.is_some() && c.node_time.as_deref() == Some(key));
        if derived {
            self.redate_edges(py, id)?;
        }
        Ok(())
    }

    /// After the ends of the edge at `position` are swapped, give it the time
    /// `edge_time_from=` dates it with, checking it first when violations raise
    pub(crate) fn after_reversal(&mut self, py: Python<'_>, position: usize) -> PyResult<()> {
        let Some(config) = self.time.clone().filter(|c| c.derive.is_some()) else {
            return Ok(());
        };
        let edge = &self.edges[position];
        let (dating, value) = self.dated(py, &config, edge.source, edge.target)?;
        let time = dated_time(&config, dating);
        let ends = (edge.id, edge.source, edge.target);
        self.check_new_edge(py, ends, (time.start, time.end), false)?;
        let edge = &mut self.edges[position];
        edge.time = Some(time);
        write_dated(py, edge, &config.start, value.as_ref())?;
        self.time_index.take();
        Ok(())
    }

    /// The configuration as a dict: `start`, `end`, `span`, `node_time`, `node_end`, `kind`
    /// (`"datetime"`, `"date"`, `"duration"`, `"int"`, `"float"` or `"ordinal"`), `tzinfo`,
    /// `order` (the stages, or `None`), `edge_time_from`, `violations`, `node_start_default`,
    /// `end_inclusive`, `end_unit`, `open_end` and `untimed` (`"always"` or `"never"`)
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
        dict.set_item("order", config.stages.as_ref().map(|s| s.labels.clone()))?;
        dict.set_item("edge_time_from", config.derive.map(|d| d.name()))?;
        let violations = if config.raise_violations {
            "raise"
        } else {
            "allow"
        };
        dict.set_item("violations", violations)?;
        let default = if config.from_beginning {
            "beginning"
        } else {
            "unknown"
        };
        dict.set_item("node_start_default", default)?;
        // A length of time is given in microseconds
        match config.inclusive {
            Inclusive::No => dict.set_item("end_inclusive", false)?,
            Inclusive::Unit => dict.set_item("end_inclusive", true)?,
            Inclusive::Length(us) => dict.set_item("end_inclusive", us)?,
        }
        dict.set_item("end_unit", config.end_unit())?;
        dict.set_item("open_end", config.open_end.as_ref().map(|v| v.bind(py)))?;
        let untimed = if config.untimed_always {
            "always"
        } else {
            "never"
        };
        dict.set_item("untimed", untimed)?;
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
    /// node's first edge, or with `node_start_default="beginning"`, at the beginning (a start
    /// of `None` is "always", and an end of `None` "still")
    #[allow(clippy::type_complexity)]
    fn lifetimes(&self, py: Python<'_>) -> PyResult<Vec<(u64, Option<i64>, Option<i64>)>> {
        let config = self.configured()?;
        let index = self.time_index();
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let declared = self.nodes[&id].time.as_ref();
            let start = match config.from_beginning {
                true => declared.and_then(|t| t.start),
                false => declared
                    .and_then(|t| t.start)
                    .or_else(|| index.first_start.get(&id).copied()),
            };
            let end = declared.and_then(|t| t.end);
            if let (Some(s), Some(e)) = (start, end) {
                if ends_before(config, s, e) {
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
    /// meet the window too; or `"all"`). With `untimed="always"`, the untimed edges are in
    /// every view. The view keeps the IDs, labels and attributes, and the configuration.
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
        let mut positions = self.time_index().positions(&bounds);
        if config.untimed_always {
            let untimed = |p: &usize| {
                self.edges[*p]
                    .time
                    .as_ref()
                    .is_none_or(|t| t.start.is_none())
            };
            positions.extend((0..self.edges.len()).filter(untimed));
            positions.sort_unstable();
        }
        let mut ids: Vec<u64> = match nodes {
            "all" => self.nodes.keys().copied().collect(),
            _ => {
                let mut keep: FxHashSet<u64> = FxHashSet::default();
                if nodes == "existing" {
                    for (id, start, end) in self.lifetimes(py)? {
                        // A start that's unknown, with no edge to infer it from, means the
                        // node never exists (unlike one from the beginning)
                        let never = start.is_none() && !config.from_beginning;
                        let gaps = self.nodes[&id].time.as_ref().map_or(&[][..], |t| &t.gaps);
                        let meets = spans(start, end, gaps)
                            .into_iter()
                            .any(|(s, e)| bounds.meets(s, e));
                        if !never && meets {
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

    /// The graph with every node and the edges `ids`, in the order they're stored, keeping the
    /// IDs, labels and attributes, and the configuration (the parts of `split()`)
    pub(crate) fn view_of_edges(&self, ids: Vec<u64>) -> PyResult<Graph> {
        let config = self.configured()?.clone();
        let keep: FxHashSet<u64> = ids.into_iter().collect();
        let mut nodes: Vec<u64> = self.nodes.keys().copied().collect();
        nodes.sort_unstable();
        let mut view = Graph::new_rust(self.directed, self.weighted);
        view.time = Some(config);
        for id in nodes {
            view.add_node_rust(self.nodes[&id].clone())?;
        }
        for edge in self.edges.iter().filter(|e| keep.contains(&e.id)) {
            view.add_edge_rust(edge.clone())?;
        }
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_split_lifetimes() {
        let gaps = [(10, 20), (30, 40)];
        // Events in a gap, and at its edges
        assert!(in_gap(10, Some(10), &gaps));
        assert!(in_gap(19, Some(19), &gaps));
        assert!(!in_gap(20, Some(20), &gaps));
        assert!(!in_gap(9, Some(9), &gaps));
        // Spans that meet a gap, end up to its start, or start from its end
        assert!(in_gap(5, Some(11), &gaps));
        assert!(in_gap(25, None, &gaps));
        assert!(!in_gap(5, Some(10), &gaps));
        assert!(!in_gap(20, Some(30), &gaps));
        assert!(!in_gap(40, None, &[(10, 20), (30, 40)]));
        assert_eq!(
            spans(Some(0), None, &gaps),
            vec![(Some(0), Some(10)), (Some(20), Some(30)), (Some(40), None)]
        );
        assert_eq!(spans(None, Some(5), &[]), vec![(None, Some(5))]);
        // A gap stays while it's inside the lifetime
        assert_eq!(clip_gaps(&gaps, Some(0), None), gaps.to_vec());
        assert_eq!(clip_gaps(&gaps, Some(15), Some(50)), vec![(30, 40)]);
        assert_eq!(clip_gaps(&gaps, None, Some(40)), vec![(10, 20)]);
        assert_eq!(clip_gaps(&gaps, Some(10), Some(41)), vec![(30, 40)]);
    }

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
