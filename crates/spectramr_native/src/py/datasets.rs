//! `DatasetIndex`: a dataset core (`datasets/`) behind the plane's thin dataset classes. Built once
//! from the split's records, picklable through its canonical bytes, and read item by item with
//! the GIL released.
//!
//! Entry values come in as Python values (bool, int, str, None, float32/float64 numpy arrays) and
//! go out by one convention: text stays `str`; bool, int and arrays become torch tensors (bool,
//! int64, float32/float64), as the owners stamp them. `get(i)` returns `(name, kind, value)` in
//! the owner's key order: `image` -> `(tensor, affine)`, `same`/`shared` -> the image name it
//! serves again, `meta` -> the value.

use super::super::core::error::Error;
use super::super::datasets::index::{Entry, Index};
use super::super::datasets::kspace_h5::{self, CoilMode};
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::sample::{Array, Entry as Slot, Meta};
use super::classes::lift::affine_array;
use super::classes::tensor::{from_array, torch};
use super::plane::{err, torch_dtype};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyTuple};

const FAMILIES: [&str; 1] = ["universal_fastmri_h5"];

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
        "a dataset entry value is bool, int, str, None or a float32/float64 array, got {}",
        v.get_type().name()?
    )))
}

fn meta_out<'py>(py: Python<'py>, m: &Meta) -> PyResult<Bound<'py, PyAny>> {
    let t = torch(py)?;
    Ok(match m {
        Meta::Str(s) => s.into_pyobject(py)?.into_any(),
        Meta::None => py.None().into_bound(py),
        Meta::Bool(b) => t.call_method1("tensor", (*b,))?,
        Meta::Int(i) => {
            let kw = PyDict::new(py);
            kw.set_item("dtype", t.getattr("int64")?)?;
            t.call_method("tensor", (*i,), Some(&kw))?
        }
        Meta::Floats { shape, values, f32 } => {
            let a = if *f32 {
                Array::owned(shape, values.iter().map(|&x| x as f32).collect())
            } else {
                Array::owned(shape, values.clone())
            };
            from_array(py, a.map_err(err)?)?
        }
        other => {
            return Err(PyTypeError::new_err(format!(
                "a dataset stamps no {other:?} value"
            )));
        }
    })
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

/// A file read whole or by slice: what an entry's derived values depend on.
type Derived = (String, bool);

#[pyclass(name = "DatasetIndex", module = "spectramr_native", frozen)]
pub struct DatasetIndex {
    index: Index,
    coil: CoilMode,
    plan: PrecisionPlan,
}

impl DatasetIndex {
    fn of(index: Index) -> PyResult<Self> {
        if !FAMILIES.contains(&index.family.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown dataset family {:?}; known: {FAMILIES:?}",
                index.family
            )));
        }
        let text = |k: &str| match index.option(k) {
            Some(Meta::Str(s)) => Ok(Some(s.clone())),
            Some(Meta::None) | None => Ok(None),
            Some(v) => Err(PyValueError::new_err(format!(
                "option {k}: {v:?} is not text"
            ))),
        };
        let coil = CoilMode::parse(&text("coil_processing_mode")?.unwrap_or("none".into()))
            .map_err(err)?;
        let mode = Mode::parse(&text("precision")?.unwrap_or("single".into())).map_err(err)?;
        let compute = match text("compute")? {
            None => None,
            Some(n) => Some(torch_dtype(&n).ok_or_else(|| {
                PyValueError::new_err(format!("compute dtype {n:?} is not a torch dtype"))
            })?),
        };
        let plan = PrecisionPlan::new(mode, compute).map_err(err)?;
        Ok(DatasetIndex { index, coil, plan })
    }
}

#[pymethods]
impl DatasetIndex {
    /// `entries`: `(path, slice or None, group, links, meta)` per item, in item order; `options`:
    /// `(name, value)` pairs. `derive` reads each file's header for the values it gives
    /// (voxel spacing), with the GIL released.
    #[new]
    #[pyo3(signature = (family, entries, options, derive = true))]
    fn new(
        py: Python<'_>,
        family: String,
        entries: &Bound<'_, PyAny>,
        options: &Bound<'_, PyAny>,
        derive: bool,
    ) -> PyResult<Self> {
        let options = pairs_in(options, meta_in)?;
        let mut out = Vec::new();
        for e in entries.try_iter()? {
            let e = e?;
            let t = e.cast::<PyTuple>()?;
            let mut entry = Entry::new(t.get_item(0)?.extract()?, t.get_item(1)?.extract()?);
            entry.group = t.get_item(2)?.extract()?;
            entry.links = pairs_in(&t.get_item(3)?, |v| v.extract())?;
            entry.meta = pairs_in(&t.get_item(4)?, meta_in)?;
            out.push(entry);
        }
        if derive {
            py.detach(|| {
                let mut seen: Vec<(Derived, Vec<(String, Meta)>)> = Vec::new();
                for e in &mut out {
                    let key = (e.path.clone(), e.slice.is_some());
                    e.derived = match seen.iter().find(|(k, _)| *k == key) {
                        Some((_, d)) => d.clone(),
                        None => {
                            let d = kspace_h5::derive(&e.path, e.slice);
                            seen.push((key, d.clone()));
                            d
                        }
                    };
                }
            });
        }
        DatasetIndex::of(Index {
            family,
            options,
            entries: out,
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

    fn get<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyList>> {
        let e = self.index.entry(i).map_err(err)?;
        let item = py
            .detach(|| kspace_h5::item(e, self.coil, &self.plan))
            .map_err(err)?;
        let (slots, _) = item.subject.into_parts();
        let mut slots: Vec<(String, Option<Slot<'static>>)> =
            slots.into_iter().map(|(k, v)| (k, Some(v))).collect();
        let out = PyList::empty(py);
        for name in &item.order {
            if let Some(l) = item.links.iter().find(|l| l.name == *name) {
                let kind = if l.same_object { "same" } else { "shared" };
                out.append((name, kind, &l.of))?;
                continue;
            }
            let slot = slots
                .iter_mut()
                .find(|(k, _)| k == name)
                .and_then(|(_, v)| v.take())
                .ok_or_else(|| err(Error::Key(name.clone())))?;
            match slot {
                Slot::Image(img) => {
                    let affine = affine_array(py, img.affine())?;
                    let tensor = from_array(py, img.into_data())?;
                    out.append((name, "image", (tensor, affine)))?;
                }
                Slot::Meta(m) => out.append((name, "meta", meta_out(py, &m)?))?,
            }
        }
        Ok(out)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DatasetIndex>()
}
