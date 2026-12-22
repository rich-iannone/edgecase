//! Edge keys: the columns that identify an edge the way the data it came from does (a
//! transaction ID, say, or a sender, a receiver and a relationship).
//!
//! `set_edge_key()` names the columns, edge attributes or the edge's `source` and `target`, and
//! no two edges can then have one value of them. The graph keeps a hash index from each key
//! value to the edge holding it, and checks every write against it: an edge being added, or an
//! attribute being written, that would give two edges one key raises, leaving the graph as it
//! was. Removing edges leaves their entries in the index, and a lookup checks that the edge an
//! entry names is still there and still has the value, so that deleting edges costs no pass
//! over the index. An edge with a part of its key missing (or `None`) has no key, like a row
//! with a null in a SQL unique column: it matches no other, and is never a duplicate.
//!
//! As with time, each edge holds the key of the graph it was stored in, so a graph built from
//! the edges of another (a view, a subgraph) takes its key from them, and goes without one,
//! with a warning, if two of its edges have one value.

use std::ffi::CString;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::graph::{Edge, Graph};

/// One column of an edge key
#[derive(Debug, PartialEq, Eq)]
enum Field {
    Source,
    Target,
    Attr(String),
}

/// The columns of an edge key
#[derive(Debug)]
pub struct KeySpec {
    pub(crate) columns: Vec<String>,
    fields: Vec<Field>,
    /// The positions of the source and target in the key, when it holds both
    ends: Option<(usize, usize)>,
}

impl KeySpec {
    fn new(columns: Vec<String>) -> PyResult<KeySpec> {
        if columns.is_empty() {
            return Err(PyValueError::new_err(
                "an edge key needs at least one column",
            ));
        }
        let mut seen = FxHashSet::default();
        for column in &columns {
            if !seen.insert(column.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "the edge key names '{column}' twice"
                )));
            }
            if column == "weight" {
                return Err(PyValueError::new_err(
                    "the weight can't be part of an edge key",
                ));
            }
        }
        let fields: Vec<Field> = columns
            .iter()
            .map(|c| match c.as_str() {
                "source" => Field::Source,
                "target" => Field::Target,
                _ => Field::Attr(c.clone()),
            })
            .collect();
        let find = |field: Field| fields.iter().position(|f| *f == field);
        let ends = find(Field::Source).zip(find(Field::Target));
        Ok(KeySpec {
            columns,
            fields,
            ends,
        })
    }

    /// Whether writing the attribute `name` can change an edge's key
    fn has_attr(&self, name: &str) -> bool {
        self.fields
            .iter()
            .any(|f| matches!(f, Field::Attr(a) if a == name))
    }

    /// Whether an edge's ends are part of its key
    fn has_ends(&self) -> bool {
        self.fields
            .iter()
            .any(|f| matches!(f, Field::Source | Field::Target))
    }

    /// The key's columns as a message names them: `tx_id`, or `(source, target, rel)`
    fn shown(&self) -> String {
        match self.columns.as_slice() {
            [column] => column.clone(),
            columns => format!("({})", columns.join(", ")),
        }
    }
}

/// A hashable Python value of no type `KeyPart` has a variant for (a date, a tuple), compared
/// as Python compares it
#[derive(Debug)]
pub(crate) struct Hashed {
    value: Py<PyAny>,
    hash: isize,
}

impl PartialEq for Hashed {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && Python::with_gil(|py| {
                self.value
                    .bind(py)
                    .eq(other.value.bind(py))
                    .unwrap_or(false)
            })
    }
}

impl Eq for Hashed {}

impl Hash for Hashed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_isize(self.hash);
    }
}

/// One part of an edge's key. Numbers that Python counts as equal (`1`, `1.0` and `True`) are
/// one part, as they're one key of a dict.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) enum KeyPart {
    /// An end of the edge, by node ID
    Node(u64),
    Int(i64),
    /// An integer beyond `i64`, by its digits
    Big(Box<str>),
    /// A float that isn't an integer, by its bits
    Float(u64),
    Str(Box<str>),
    Other(Hashed),
}

pub(crate) type KeyValue = Box<[KeyPart]>;

/// An edge key value and its holder's ID, or none, before and after a write
pub(crate) type KeyChange = (u64, Option<KeyValue>, Option<KeyValue>);

/// The part of a key that `value` (not `None`), the edge key's column `name`, makes
fn key_part(value: &Bound<'_, PyAny>, name: &str) -> PyResult<KeyPart> {
    if let Ok(flag) = value.downcast::<PyBool>() {
        return Ok(KeyPart::Int(flag.is_true() as i64));
    }
    if let Ok(text) = value.downcast::<PyString>() {
        return Ok(KeyPart::Str(text.to_cow()?.into()));
    }
    if value.is_instance_of::<PyInt>() {
        return int_part(value);
    }
    if let Ok(float) = value.downcast::<PyFloat>() {
        return float_part(float.value(), name);
    }
    // NumPy's scalars (int64, float32) as the Python values they hold
    let numpy = value
        .get_type()
        .module()
        .is_ok_and(|m| m.to_cow().is_ok_and(|m| m == "numpy"));
    if numpy && value.hasattr("item")? {
        let item = value.call_method0("item")?;
        if !item.get_type().is(&value.get_type()) {
            return key_part(&item, name);
        }
    }
    if value.hasattr("__index__")? {
        return int_part(&value.call_method0("__index__")?);
    }
    match value.hash() {
        Ok(hash) => Ok(KeyPart::Other(Hashed {
            value: value.clone().unbind(),
            hash,
        })),
        Err(_) => Err(PyTypeError::new_err(format!(
            "the edge key's '{name}' can't be a {}, which isn't hashable",
            value.get_type().name()?
        ))),
    }
}

fn int_part(value: &Bound<'_, PyAny>) -> PyResult<KeyPart> {
    Ok(match value.extract::<i64>() {
        Ok(n) => KeyPart::Int(n),
        Err(_) => KeyPart::Big(value.str()?.to_cow()?.into()),
    })
}

fn float_part(x: f64, name: &str) -> PyResult<KeyPart> {
    if x.is_nan() {
        return Err(PyValueError::new_err(format!(
            "the edge key's '{name}' can't be NaN"
        )));
    }
    // 2^63 is the first float past i64; an integer past it is a `Big`, as the int it equals
    if x.fract() == 0.0 && x.abs() < 9.223_372_036_854_776e18 {
        return Ok(KeyPart::Int(x as i64));
    }
    if x.fract() == 0.0 {
        return Ok(KeyPart::Big(format!("{x:.0}").into()));
    }
    Ok(KeyPart::Float(x.to_bits()))
}

impl Graph {
    /// The key, under `spec`, of an edge from `source` to `target` with the attributes
    /// `attrs`, with `set` (an attribute being given a value) in place of the dict's value; or
    /// `None` if a part is missing or `None`. An undirected edge's ends are in ID order.
    fn key_of(
        &self,
        spec: &KeySpec,
        (source, target): (u64, u64),
        attrs: Option<&Bound<'_, PyDict>>,
        set: Option<(&str, &Bound<'_, PyAny>)>,
    ) -> PyResult<Option<KeyValue>> {
        let mut parts = Vec::with_capacity(spec.fields.len());
        for field in &spec.fields {
            parts.push(match field {
                Field::Source => KeyPart::Node(source),
                Field::Target => KeyPart::Node(target),
                Field::Attr(name) => {
                    let value = match set {
                        Some((key, value)) if key == name => Some(value.clone()),
                        _ => match attrs {
                            Some(attrs) => attrs.get_item(name)?,
                            None => None,
                        },
                    };
                    match value.filter(|v| !v.is_none()) {
                        Some(value) => key_part(&value, name)?,
                        None => return Ok(None),
                    }
                }
            });
        }
        if let Some((i, j)) = spec.ends.filter(|_| !self.directed && source > target) {
            parts.swap(i, j);
        }
        Ok(Some(parts.into_boxed_slice()))
    }

    /// The key of an edge, under `spec`
    fn edge_key_of(
        &self,
        py: Python<'_>,
        spec: &KeySpec,
        edge: &Edge,
    ) -> PyResult<Option<KeyValue>> {
        let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
        self.key_of(spec, (edge.source, edge.target), attrs.as_ref(), None)
    }

    /// The edge that has the key `value` (under the graph's key, `spec`), if any
    fn holder(&self, py: Python<'_>, spec: &KeySpec, value: &KeyValue) -> PyResult<Option<u64>> {
        let Some(&id) = self.key_index.get(value) else {
            return Ok(None);
        };
        // The entry may be stale: its edge removed, or given another key
        let Some(position) = self.edge_position(id) else {
            return Ok(None);
        };
        let key = self.edge_key_of(py, spec, &self.edges[position])?;
        Ok((key.as_ref() == Some(value)).then_some(id))
    }

    /// A key value as a message shows it, as Python would, with nodes by label
    fn key_text(&self, py: Python<'_>, spec: &KeySpec, value: &KeyValue) -> String {
        let parts: Vec<String> = value
            .iter()
            .map(|part| match part {
                KeyPart::Node(id) => match self.nodes.get(id).and_then(|n| n.label.as_ref()) {
                    Some(label) => py_repr(PyString::new(py, label).as_any()),
                    None => id.to_string(),
                },
                KeyPart::Int(n) => n.to_string(),
                KeyPart::Big(digits) => digits.to_string(),
                KeyPart::Float(bits) => py_repr(PyFloat::new(py, f64::from_bits(*bits)).as_any()),
                KeyPart::Str(text) => py_repr(PyString::new(py, text).as_any()),
                KeyPart::Other(hashed) => py_repr(hashed.value.bind(py)),
            })
            .collect();
        let value = match parts.as_slice() {
            [part] => part.clone(),
            parts => format!("({})", parts.join(", ")),
        };
        format!("{} = {value}", spec.shown())
    }

    /// The error for a key value that the edge `holder` already has
    fn taken(&self, py: Python<'_>, spec: &KeySpec, value: &KeyValue, holder: u64) -> PyErr {
        PyValueError::new_err(format!(
            "edge {holder} already has the edge key {}",
            self.key_text(py, spec, value)
        ))
    }

    /// The error for a key value given to two of a batch of edges
    fn given_twice(&self, py: Python<'_>, spec: &KeySpec, value: &KeyValue) -> PyErr {
        PyValueError::new_err(format!(
            "two of the edges would have the edge key {}",
            self.key_text(py, spec, value)
        ))
    }

    /// The index of the stored edges' keys under `spec`, or the IDs of two edges with one key
    /// and that key
    #[allow(clippy::type_complexity)]
    fn key_index_for(
        &self,
        py: Python<'_>,
        spec: &KeySpec,
    ) -> PyResult<Result<FxHashMap<KeyValue, u64>, (u64, u64, KeyValue)>> {
        let mut index = FxHashMap::with_capacity_and_hasher(self.edges.len(), Default::default());
        for edge in &self.edges {
            if let Some(value) = self.edge_key_of(py, spec, edge)? {
                if let Some(&other) = index.get(&value) {
                    return Ok(Err((other, edge.id, value)));
                }
                index.insert(value, edge.id);
            }
        }
        Ok(Ok(index))
    }

    /// Give the graph the edge key `columns` (or none, with `None`), raising if two edges
    /// have one value of it
    pub(crate) fn set_edge_key(
        &mut self,
        py: Python<'_>,
        columns: Option<Vec<String>>,
    ) -> PyResult<()> {
        let Some(columns) = columns else {
            self.clear_key();
            self.key_off = false;
            return Ok(());
        };
        let spec = Arc::new(KeySpec::new(columns)?);
        let index = match self.key_index_for(py, &spec)? {
            Ok(index) => index,
            Err((a, b, value)) => {
                return Err(PyValueError::new_err(format!(
                    "edges {a} and {b} both have {}, so it can't be the edge key",
                    self.key_text(py, &spec, &value)
                )))
            }
        };
        for edge in &mut self.edges {
            edge.key = Some(spec.clone());
        }
        self.edge_key = Some(spec);
        self.key_index = index;
        self.key_off = false;
        Ok(())
    }

    /// The graph's edge key's columns, if it has one
    pub(crate) fn edge_key_columns(&self) -> Option<Vec<String>> {
        self.edge_key.as_ref().map(|spec| spec.columns.clone())
    }

    fn clear_key(&mut self) {
        self.edge_key = None;
        self.key_index = FxHashMap::default();
        for edge in &mut self.edges {
            edge.key = None;
        }
    }

    /// Leave the graph without an edge key for good, warning with `why`
    fn drop_key(&mut self, py: Python<'_>, why: String) {
        self.clear_key();
        self.key_off = true;
        let message = format!("the resulting graph has no edge key, since {why}");
        let message = CString::new(message).unwrap_or_default();
        // A warning turned into an error can't be raised from here, and is reported as
        // unraisable
        let level = crate::utils::user_stacklevel(py);
        if let Err(err) = PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, level) {
            err.write_unraisable(py, None);
        }
    }

    /// Check that `edges`, about to be stored, would leave no two edges with one key, among
    /// themselves or with the edges stored
    pub(crate) fn check_new_keys(&self, edges: &[Edge]) -> PyResult<()> {
        let Some(spec) = self.edge_key.as_deref() else {
            return Ok(());
        };
        Python::with_gil(|py| {
            let mut seen = FxHashSet::default();
            for edge in edges {
                let Some(value) = self.edge_key_of(py, spec, edge)? else {
                    continue;
                };
                if let Some(holder) = self.holder(py, spec, &value)? {
                    return Err(self.taken(py, spec, &value, holder));
                }
                if seen.contains(&value) {
                    return Err(self.given_twice(py, spec, &value));
                }
                seen.insert(value);
            }
            Ok(())
        })
    }

    /// Enter the key of an edge about to be stored in the index, the strict paths having
    /// checked it's free. An edge from another graph (by way of a method building one) brings
    /// that graph's key to a graph without one; where its key is taken, or the edges come
    /// with different keys, the graph is left without one, with a warning.
    pub(crate) fn key_edge(&mut self, edge: &mut Edge) {
        if self.key_off || (self.edge_key.is_none() && edge.key.is_none()) {
            edge.key = None;
            return;
        }
        Python::with_gil(|py| {
            let spec = match (&self.edge_key, &edge.key) {
                (Some(spec), Some(carried)) if carried.columns != spec.columns => {
                    let why = "its edges come with different edge keys".to_string();
                    edge.key = None;
                    return self.drop_key(py, why);
                }
                (Some(spec), _) => spec.clone(),
                (None, Some(carried)) => {
                    let carried = carried.clone();
                    match self.key_index_for(py, &carried) {
                        Ok(Ok(index)) => {
                            for stored in &mut self.edges {
                                stored.key = Some(carried.clone());
                            }
                            self.key_index = index;
                            self.edge_key = Some(carried.clone());
                            carried
                        }
                        Ok(Err((a, b, value))) => {
                            let why = format!("edges {a} and {b} both have {}", {
                                self.key_text(py, &carried, &value)
                            });
                            edge.key = None;
                            return self.drop_key(py, why);
                        }
                        Err(err) => {
                            edge.key = None;
                            return self.drop_key(py, err.value(py).to_string());
                        }
                    }
                }
                (None, None) => unreachable!("handled above"),
            };
            edge.key = Some(spec.clone());
            let found = self
                .edge_key_of(py, &spec, edge)
                .and_then(|value| match value {
                    Some(value) => Ok(Some((self.holder(py, &spec, &value)?, value))),
                    None => Ok(None),
                });
            match found {
                Ok(None) => {}
                Ok(Some((None, value))) => {
                    self.key_index.insert(value, edge.id);
                }
                Ok(Some((Some(holder), value))) => {
                    let why = format!(
                        "edges {holder} and {} both have {}",
                        edge.id,
                        self.key_text(py, &spec, &value)
                    );
                    edge.key = None;
                    self.drop_key(py, why);
                }
                Err(err) => {
                    edge.key = None;
                    self.drop_key(py, err.value(py).to_string());
                }
            }
        })
    }

    /// Check that giving `value` to the attribute `name` of the edge at `position` leaves no
    /// two edges with one key, returning the edge's key before and after if `name` is part
    /// of it
    pub(crate) fn key_for_set(
        &self,
        py: Python<'_>,
        position: usize,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Option<KeyChange>> {
        let Some(spec) = self.edge_key.as_deref().filter(|s| s.has_attr(name)) else {
            return Ok(None);
        };
        let edge = &self.edges[position];
        let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
        let ends = (edge.source, edge.target);
        let old = self.key_of(spec, ends, attrs.as_ref(), None)?;
        let new = self.key_of(spec, ends, attrs.as_ref(), Some((name, value)))?;
        if let Some(new) = &new {
            if let Some(holder) = self.holder(py, spec, new)?.filter(|&h| h != edge.id) {
                return Err(self.taken(py, spec, new, holder));
            }
        }
        Ok(Some((edge.id, old, new)))
    }

    /// `key_for_set()` for values given to the attribute `name` of the edges at `positions`,
    /// all checked at once, so that edges can trade keys
    pub(crate) fn keys_for_set_many(
        &self,
        py: Python<'_>,
        name: &str,
        positions: &[usize],
        values: &[PyObject],
    ) -> PyResult<Vec<KeyChange>> {
        let Some(spec) = self.edge_key.as_deref().filter(|s| s.has_attr(name)) else {
            return Ok(Vec::new());
        };
        let mut changes = Vec::with_capacity(positions.len());
        for (&position, value) in positions.iter().zip(values) {
            let edge = &self.edges[position];
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            let ends = (edge.source, edge.target);
            let old = self.key_of(spec, ends, attrs.as_ref(), None)?;
            let new = self.key_of(spec, ends, attrs.as_ref(), Some((name, value.bind(py))))?;
            changes.push((edge.id, old, new));
        }
        self.check_final_keys(py, spec, &changes)?;
        Ok(changes)
    }

    /// The keys before and after of the edges at `positions` being given the attributes
    /// `merged` (theirs with the edits in place), checked as `keys_for_set_many()` checks
    /// them; `changed` holds the names each edit writes
    pub(crate) fn keys_for_edits(
        &self,
        py: Python<'_>,
        positions: &[usize],
        merged: &[Bound<'_, PyDict>],
        changed: &[Vec<String>],
    ) -> PyResult<Vec<KeyChange>> {
        let Some(spec) = self.edge_key.as_deref() else {
            return Ok(Vec::new());
        };
        if !changed.iter().flatten().any(|name| spec.has_attr(name)) {
            return Ok(Vec::new());
        }
        // Every edge edited is in the check, so that one whose key stays counts as holding it
        let mut changes = Vec::with_capacity(positions.len());
        for (&position, attrs) in positions.iter().zip(merged) {
            let edge = &self.edges[position];
            let old = self.edge_key_of(py, spec, edge)?;
            let new = self.key_of(spec, (edge.source, edge.target), Some(attrs), None)?;
            changes.push((edge.id, old, new));
        }
        self.check_final_keys(py, spec, &changes)?;
        Ok(changes)
    }

    /// Check that edges taking the keys of `changes` would leave no two edges with one key:
    /// no two of these, and none of these with the key of an edge not among them
    fn check_final_keys(
        &self,
        py: Python<'_>,
        spec: &KeySpec,
        changes: &[KeyChange],
    ) -> PyResult<()> {
        let edited: FxHashSet<u64> = changes.iter().map(|(id, _, _)| *id).collect();
        let mut seen: FxHashMap<&KeyValue, u64> = FxHashMap::default();
        for (id, _, new) in changes {
            let Some(new) = new else {
                continue;
            };
            if seen.insert(new, *id).is_some_and(|other| other != *id) {
                return Err(self.given_twice(py, spec, new));
            }
            if let Some(holder) = self.holder(py, spec, new)? {
                if !edited.contains(&holder) {
                    return Err(self.taken(py, spec, new, holder));
                }
            }
        }
        Ok(())
    }

    /// Move the entries of edges in the index after the writes `changes` were checked for
    pub(crate) fn rekey(&mut self, changes: Vec<KeyChange>) {
        for (id, old, _) in &changes {
            if let Some(old) = old {
                if self.key_index.get(old) == Some(id) {
                    self.key_index.remove(old);
                }
            }
        }
        for (id, _, new) in changes {
            if let Some(new) = new {
                self.key_index.insert(new, id);
            }
        }
    }

    /// Check that swapping the ends of the edge at `position` leaves no two edges with one
    /// key, returning its key before and after if its ends are part of it
    pub(crate) fn key_for_reversal(
        &self,
        py: Python<'_>,
        position: usize,
    ) -> PyResult<Option<KeyChange>> {
        let Some(spec) = self.edge_key.as_deref().filter(|s| s.has_ends()) else {
            return Ok(None);
        };
        let edge = &self.edges[position];
        let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
        let old = self.key_of(spec, (edge.source, edge.target), attrs.as_ref(), None)?;
        let new = self.key_of(spec, (edge.target, edge.source), attrs.as_ref(), None)?;
        if let Some(new) = &new {
            if let Some(holder) = self.holder(py, spec, new)?.filter(|&h| h != edge.id) {
                return Err(self.taken(py, spec, new, holder));
            }
        }
        Ok(Some((edge.id, old, new)))
    }

    /// For each row of `columns` (one for each of the edge key's, with node IDs for the
    /// `source` and `target`, and `None` where the row has no value): the ID of the edge with
    /// the row's key, and the index of the first row before it with the same key
    #[allow(clippy::type_complexity)]
    pub(crate) fn edge_ids_for_keys(
        &self,
        py: Python<'_>,
        columns: Vec<Vec<PyObject>>,
    ) -> PyResult<(Vec<Option<u64>>, Vec<Option<usize>>)> {
        let Some(spec) = self.edge_key.as_deref() else {
            return Err(PyValueError::new_err("the graph has no edge key"));
        };
        if columns.len() != spec.fields.len() {
            return Err(PyValueError::new_err(format!(
                "{} columns for an edge key of {}",
                columns.len(),
                spec.fields.len()
            )));
        }
        let rows = columns.first().map_or(0, Vec::len);
        if columns.iter().any(|c| c.len() != rows) {
            return Err(PyValueError::new_err("the key columns differ in length"));
        }
        let (mut holders, mut firsts) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut first_row: FxHashMap<KeyValue, usize> = FxHashMap::default();
        'rows: for row in 0..rows {
            let mut parts = Vec::with_capacity(spec.fields.len());
            for (field, column) in spec.fields.iter().zip(&columns) {
                let value = column[row].bind(py);
                if value.is_none() {
                    holders.push(None);
                    firsts.push(None);
                    continue 'rows;
                }
                parts.push(match field {
                    Field::Source | Field::Target => KeyPart::Node(value.extract()?),
                    Field::Attr(name) => key_part(value, name)?,
                });
            }
            if let Some((i, j)) = spec.ends.filter(|_| !self.directed) {
                if let (KeyPart::Node(a), KeyPart::Node(b)) = (&parts[i], &parts[j]) {
                    if a > b {
                        parts.swap(i, j);
                    }
                }
            }
            let value = parts.into_boxed_slice();
            holders.push(self.holder(py, spec, &value)?);
            match first_row.get(&value) {
                Some(&first) => firsts.push(Some(first)),
                None => {
                    firsts.push(None);
                    first_row.insert(value, row);
                }
            }
        }
        Ok((holders, firsts))
    }

    /// What makes `edge`, one of this graph's, the same edge as another between its ends, for
    /// the methods that merge edges: its edge key, or without one, its time. With `undirected`,
    /// the key has the edge's ends in ID order, as an undirected graph's would.
    pub(crate) fn sameness(
        &self,
        py: Python<'_>,
        edge: &Edge,
        undirected: bool,
    ) -> PyResult<Sameness> {
        if let Some(spec) = edge.key.as_deref() {
            let ends = if undirected && edge.source > edge.target {
                (edge.target, edge.source)
            } else {
                (edge.source, edge.target)
            };
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py).clone());
            if let Some(value) = self.key_of(spec, ends, attrs.as_ref(), None)? {
                return Ok(Sameness::Key(value));
            }
        }
        Ok(match edge.time.as_deref() {
            Some(time) => Sameness::Time(time.config.kind, time.start, time.end),
            None => Sameness::Plain,
        })
    }
}

/// What makes two edges between the same ends the same edge, when `to_undirected()`,
/// `union()` and `compose()` merge them: the same edge key, or the same time (two events of a
/// pair at different times are two edges), or neither
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) enum Sameness {
    Key(KeyValue),
    Time(crate::temporal::TimeKind, Option<i64>, Option<i64>),
    Plain,
}

fn py_repr(value: &Bound<'_, PyAny>) -> String {
    value
        .repr()
        .map(|r| r.to_string())
        .unwrap_or_else(|_| "?".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_python_counts_as_equal_are_one_part() {
        Python::with_gil(|py| {
            let part = |code: &str| {
                let value = py.eval(&CString::new(code).unwrap(), None, None).unwrap();
                key_part(&value, "k").unwrap()
            };
            assert_eq!(part("1"), part("1.0"));
            assert_eq!(part("1"), part("True"));
            assert_ne!(part("1"), part("'1'"));
            assert_eq!(part("2**70"), part("2.0**70"));
            assert_ne!(part("1.5"), part("2.5"));
            assert_eq!(part("(1, 'a')"), part("(1, 'a')"));
            let value = py.eval(c"float('nan')", None, None).unwrap();
            assert!(key_part(&value, "k").is_err());
            let value = py.eval(c"[1]", None, None).unwrap();
            assert!(key_part(&value, "k").is_err());
        });
    }

    #[test]
    fn a_key_without_both_ends_has_no_ends() {
        let spec = KeySpec::new(vec!["source".into(), "rel".into()]).unwrap();
        assert!(spec.ends.is_none());
        assert!(spec.has_ends());
        assert!(spec.has_attr("rel"));
        assert!(KeySpec::new(vec!["weight".into()]).is_err());
        assert!(KeySpec::new(vec!["a".into(), "a".into()]).is_err());
        assert!(KeySpec::new(Vec::new()).is_err());
    }
}
