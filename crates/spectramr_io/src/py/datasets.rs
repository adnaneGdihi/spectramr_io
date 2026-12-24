//! `DatasetIndex`: a dataset core (`datasets/`) behind the plane's thin dataset classes. Built once
//! from the split's records, picklable through its canonical bytes, and read item by item with
//! the GIL released.
//!
//! Entry values come in as Python values (bool, int, str, None, float32/float64 numpy arrays);
//! `get(i, ...)` reads and builds item `i` with the GIL released and hands it back as one plane
//! `Subject` (`datasets_item`).
//!
//! Every read goes through the reader cache's item tier (`core::read_cache_tier`): a family that
//! draws nothing and whose head stages keep no state builds a function of (index, item, files), so
//! its items may be served from the tier; any other family's reads only record which blocks each
//! item reads, for the block tier's eviction.

use super::super::core::error::Error;
use super::super::core::read_cache_device::{self as device, Outcome};
use super::super::core::read_cache_tier;
use super::super::core::refusal::Refusal;
use super::super::datasets::family::{Family, Missing};
use super::super::datasets::index::{Entry, Index};
use super::super::datasets::item::Item;
use super::super::datasets::kspace_h5;
use super::super::plan::heads::{self, Heads};
use super::super::sample::Meta;
use super::classes::chain::key;
use super::classes::meta_py::meta_in;
use super::datasets_item::{Classes, subject};
use super::datasets_traced;
use super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

/// A dataset entry value (`meta_in` never answers `None` when not strict).
fn loose(v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    Ok(meta_in(v, false)?.unwrap_or(Meta::None))
}

/// An option value: an entry value, or a Python float (an item stamps no float, an option may).
fn option_in(v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    if let Ok(f) = v.cast::<pyo3::types::PyFloat>() {
        return Ok(Meta::Float(f.value()));
    }
    if let Ok(l) = v.cast::<PyList>() {
        return l
            .iter()
            .map(|x| option_in(&x))
            .collect::<PyResult<_>>()
            .map(Meta::List);
    }
    loose(v)
}

fn pairs_in<T>(
    obj: &Bound<'_, PyAny>,
    f: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<(String, T)>> {
    obj.try_iter()?
        .map(|kv| {
            let (k, v): (String, Bound<'_, PyAny>) = kv?.extract()?;
            Ok((k, f(&v)?))
        })
        .collect()
}

#[pyclass(name = "DatasetIndex", module = "spectramr_io", frozen)]
pub struct DatasetIndex {
    index: Index,
    family: Box<dyn Family>,
    heads: Heads,
    /// The index's identity in the reader cache: the leading 128 bits of its digest.
    cache_id: u128,
    /// Whether its items may be served from the item tier.
    cacheable: bool,
}

fn cache_id(index: &Index) -> u128 {
    let h = blake2b_simd::Params::new()
        .hash_length(16)
        .hash(&index.encode());
    let mut b = [0u8; 16];
    b.copy_from_slice(h.as_bytes());
    u128::from_le_bytes(b)
}

impl DatasetIndex {
    pub(super) fn of(index: Index) -> PyResult<Self> {
        let (family, heads) = heads::open(&index.family, &index.options).map_err(err)?;
        Ok(Self::with(index, family, heads))
    }

    fn with(index: Index, family: Box<dyn Family>, heads: Heads) -> Self {
        let cacheable = !family.draws() && !heads.keeps_state();
        DatasetIndex {
            cache_id: cache_id(&index),
            cacheable,
            index,
            family,
            heads,
        }
    }

    /// The active draw scope's key when the family draws.
    fn draw_key(&self, py: Python<'_>) -> PyResult<super::super::datasets::family::Key> {
        Ok(if self.family.draws() {
            key(py)?
        } else {
            Err(Missing::Scope)
        })
    }

    pub(super) fn index(&self) -> &Index {
        &self.index
    }

    pub(super) fn cache_id(&self) -> u128 {
        self.cache_id
    }

    /// Hint the stored bytes item `i` will read under `key` (`Family::advise`); the bytes hinted.
    pub(super) fn advise(
        &self,
        i: usize,
        key: &super::super::datasets::family::Key,
    ) -> super::super::core::error::Result<u64> {
        self.family.advise(i, self.index.entry(i)?, key)
    }

    /// Item `i`, through the reader cache's item tier when the family allows it.
    fn item(
        &self,
        i: usize,
        key: &super::super::datasets::family::Key,
    ) -> super::super::core::error::Result<Item> {
        let r = (self.cache_id, i as u32);
        let build = || heads::item_at(&*self.family, &self.heads, &self.index, i, key);
        if !self.cacheable {
            return read_cache_tier::reading(r, build);
        }
        read_cache_tier::item(r, &self.paths(i)?, Item::nbytes, build)
    }

    fn paths(&self, i: usize) -> super::super::core::error::Result<Vec<String>> {
        let e = self.index.entry(i)?;
        Ok(std::iter::once(e.path.clone())
            .chain(e.links.iter().map(|(_, p)| p.clone()))
            .collect())
    }

    /// Item `i`, or inside a hole scope (`read_cache_device`) the hollow item when the consumer
    /// holds it on the device; a missed item's skeleton is offered for admission.
    fn item_or_hole(
        &self,
        i: usize,
        key: &super::super::datasets::family::Key,
    ) -> super::super::core::error::Result<(Item, Option<(bool, u32)>)> {
        if !(self.cacheable && device::holes_open()) {
            return Ok((self.item(i, key)?, None));
        }
        let r = (self.cache_id, i as u32);
        if let Some(v) = device::take(r) {
            let h = (v.downcast_ref::<Item>())
                .ok_or_else(|| Error::Value("not an item skeleton".into()))
                .and_then(Item::hollow);
            if h.is_err() {
                device::release(r);
            }
            return Ok((h?, Some((true, r.1))));
        }
        let ids = device::identify(&self.paths(i)?);
        let item = self.item(i, key)?;
        device::offer(r, item.hollow()?, ids);
        Ok((item, Some((false, r.1))))
    }
}

#[pymethods]
impl DatasetIndex {
    /// `entries`: `(path, slice or None, group, links, meta[, derived])` per item, in item order
    /// (`derived`: values the owner computed at build, not stamped); `options`:
    /// `(name, value)` pairs. The family's `derive` then reads each file's header for the values
    /// it gives (voxel spacing), with the GIL released.
    #[new]
    #[pyo3(signature = (family, entries, options))]
    fn new(
        py: Python<'_>,
        family: String,
        entries: &Bound<'_, PyAny>,
        options: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let options = pairs_in(options, option_in)?;
        let mut out = Vec::new();
        for e in entries.try_iter()? {
            let e = e?;
            let t = e.cast::<PyTuple>()?;
            if t.len() > 6 {
                return Err(PyValueError::new_err(format!(
                    "a dataset entry is (path, slice, group, links, meta[, derived]), got {} \
                     elements",
                    t.len()
                )));
            }
            let mut entry = Entry::new(t.get_item(0)?.extract()?, t.get_item(1)?.extract()?);
            entry.group = t.get_item(2)?.extract()?;
            entry.links = pairs_in(&t.get_item(3)?, |v| v.extract())?;
            entry.meta = pairs_in(&t.get_item(4)?, loose)?;
            if t.len() > 5 {
                entry.derived = pairs_in(&t.get_item(5)?, loose)?;
            }
            out.push(entry);
        }
        let (built, heads) = heads::open(&family, &options).map_err(err)?;
        py.detach(|| built.derive(&mut out)).map_err(err)?;
        let index = Index {
            family,
            options,
            entries: out,
        };
        Ok(Self::with(index, built, heads))
    }

    /// Raises `NotImplementedError` for the first of `options` (each one an option the owner
    /// serves and `family` plans) and `ValueError` for a name `family` does not plan.
    #[staticmethod]
    fn refuse(family: &str, options: &Bound<'_, PyAny>) -> PyResult<()> {
        super::super::datasets::family::refuse(family, &pairs_in(options, loose)?).map_err(err)
    }

    /// The text of the refusal of `what` of plane `class` (`Refusal::not_ported`).
    #[staticmethod]
    fn not_ported_text(class: &str, owner: &str, what: &str) -> String {
        Refusal::not_ported(class, owner, what).to_string()
    }

    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        DatasetIndex::of(Index::decode(bytes).map_err(err)?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.index.encode())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let ctor = slf.get_type().getattr("from_bytes")?;
        let args = PyTuple::new(py, [slf.get().to_bytes(py)])?;
        PyTuple::new(py, [ctor, args.into_any()])
    }

    fn __len__(&self) -> usize {
        self.index.len()
    }

    /// blake2b-256 of the canonical bytes (hex): the index's provenance identity.
    fn digest(&self) -> String {
        self.index.digest()
    }

    #[getter]
    fn family(&self) -> &str {
        &self.index.family
    }

    /// `(group, item count)` in first-seen order.
    fn groups(&self) -> Vec<(String, usize)> {
        self.index.groups()
    }

    /// `(path, slice)` of item `i`, read from the index alone.
    fn entry(&self, i: usize) -> PyResult<(String, Option<i64>)> {
        let e = self.index.entry(i).map_err(err)?;
        Ok((e.path.clone(), e.slice))
    }

    /// Item `i` as a plane `Subject` of `subject_cls` with `image_cls` images (`datasets_item`);
    /// `notes` is called with the owner's warnings for the item, when there are any.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (i, image_cls, subject_cls, reader, notes = None, label_cls = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        i: usize,
        image_cls: Bound<'py, PyAny>,
        subject_cls: Bound<'py, PyAny>,
        reader: Bound<'py, PyAny>,
        notes: Option<Bound<'py, PyAny>>,
        label_cls: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let key = self.draw_key(py)?;
        let (item, seen) = py.detach(|| self.item_or_hole(i, &key)).map_err(err)?;
        if let Some(f) = notes.filter(|_| !item.notes.is_empty()) {
            f.call1((item.notes.clone(),))?;
        }
        let classes = Classes {
            image: image_cls,
            label: label_cls,
            subject: subject_cls,
            reader,
        };
        let s = subject(py, item, &classes);
        if let Some((hole, i)) = seen {
            let r = (self.cache_id, i);
            match &s {
                Ok(s) => device::record(Outcome {
                    r,
                    hole,
                    object: s.as_ptr() as usize,
                }),
                Err(_) if hole => device::release(r),
                Err(_) => {}
            }
        }
        s
    }

    /// `get` with the loader's snapshot records its family takes on the same item path
    /// (`heads::item_traced`), as `(subject, records)` (`datasets_traced`). Built fresh, never
    /// through the item tier, so a snapshot sees the full host item where the consumer holds it
    /// on the device; a family that records nothing raises `NotImplementedError`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (i, image_cls, subject_cls, reader, notes = None, label_cls = None))]
    fn get_traced<'py>(
        &self,
        py: Python<'py>,
        i: usize,
        image_cls: Bound<'py, PyAny>,
        subject_cls: Bound<'py, PyAny>,
        reader: Bound<'py, PyAny>,
        notes: Option<Bound<'py, PyAny>>,
        label_cls: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let key = self.draw_key(py)?;
        let build = || heads::item_traced(&*self.family, &self.heads, &self.index, i, &key);
        let r = (self.cache_id, i as u32);
        let (item, records) = py
            .detach(|| read_cache_tier::reading(r, build))
            .map_err(err)?;
        if let Some(f) = notes.filter(|_| !item.notes.is_empty()) {
            f.call1((item.notes.clone(),))?;
        }
        let classes = Classes {
            image: image_cls,
            label: label_cls,
            subject: subject_cls,
            reader,
        };
        let s = subject(py, item, &classes)?;
        PyTuple::new(py, [s, datasets_traced::records(py, records)?.into_any()])
    }
}

/// `_read_kspace_shape`: the `kspace` header shape (a trailing re/im axis dropped), or `None`.
#[pyfunction]
fn m4raw_kspace_shape<'py>(py: Python<'py>, path: String) -> PyResult<Option<Bound<'py, PyTuple>>> {
    match py.detach(|| kspace_h5::kspace_shape(&path)) {
        Some(s) => Ok(Some(PyTuple::new(py, s)?)),
        None => Ok(None),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(m4raw_kspace_shape, m)?)?;
    m.add_class::<DatasetIndex>()
}
