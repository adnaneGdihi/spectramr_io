//! `DatasetIndex`: a dataset core (`datasets/`) behind the plane's thin dataset classes. Built once
//! from the split's records, picklable through its canonical bytes, and read item by item with
//! the GIL released.
//!
//! Entry values come in as Python values (bool, int, str, None, float32/float64 numpy arrays);
//! `get(i, ...)` reads and builds item `i` with the GIL released and hands it back as one plane
//! `Subject` (`datasets_item`).

use super::super::datasets::family::{self, Family, Missing};
use super::super::datasets::index::{Entry, Index};
use super::super::datasets::kspace_h5;
use super::super::sample::Meta;
use super::classes::chain::key;
use super::datasets_item::{Classes, subject};
use super::plane::err;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyList, PyTuple};

fn meta_in(v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    if v.is_none() {
        return Ok(Meta::None);
    }
    if v.is_instance_of::<PyBool>() {
        return Ok(Meta::Bool(v.extract()?));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Meta::Int(i));
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(Meta::Str(s));
    }
    if let Ok(l) = v.cast::<PyList>() {
        return l
            .iter()
            .map(|x| meta_in(&x))
            .collect::<PyResult<_>>()
            .map(Meta::List);
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let values = a.as_array().iter().map(|&x| f64::from(x)).collect();
        return Ok(Meta::Floats {
            shape: a.shape().to_vec(),
            values,
            f32: true,
        });
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let values = a.as_array().iter().copied().collect();
        return Ok(Meta::Floats {
            shape: a.shape().to_vec(),
            values,
            f32: false,
        });
    }
    Err(PyTypeError::new_err(format!(
        "a dataset entry value is bool, int, str, None, a list of those or a float32/float64 \
         array, got {}",
        v.get_type().name()?
    )))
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

#[pyclass(name = "DatasetIndex", module = "spectramr_native", frozen)]
pub struct DatasetIndex {
    index: Index,
    family: Box<dyn Family>,
}

impl DatasetIndex {
    fn of(index: Index) -> PyResult<Self> {
        let family = family::parse(&index.family, &index.options).map_err(err)?;
        Ok(DatasetIndex { index, family })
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
        let options = pairs_in(options, meta_in)?;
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
            entry.meta = pairs_in(&t.get_item(4)?, meta_in)?;
            if t.len() > 5 {
                entry.derived = pairs_in(&t.get_item(5)?, meta_in)?;
            }
            out.push(entry);
        }
        let built = family::parse(&family, &options).map_err(err)?;
        py.detach(|| built.derive(&mut out)).map_err(err)?;
        let index = Index {
            family,
            options,
            entries: out,
        };
        Ok(DatasetIndex {
            index,
            family: built,
        })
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
        let e = self.index.entry(i).map_err(err)?;
        let key = if self.family.draws() {
            key(py)?
        } else {
            Err(Missing::Scope)
        };
        let item = py.detach(|| self.family.item(i, e, &key)).map_err(err)?;
        if let Some(f) = notes.filter(|_| !item.notes.is_empty()) {
            f.call1((item.notes.clone(),))?;
        }
        let classes = Classes {
            image: image_cls,
            label: label_cls,
            subject: subject_cls,
            reader,
        };
        subject(py, item, &classes)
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
