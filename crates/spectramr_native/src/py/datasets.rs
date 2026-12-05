//! `DatasetIndex`: a dataset core (`datasets/`) behind the plane's thin dataset classes. Built once
//! from the split's records, picklable through its canonical bytes, and read item by item with
//! the GIL released.
//!
//! Entry values come in as Python values (bool, int, str, None, float32/float64 numpy arrays);
//! `get(i, ...)` reads and builds item `i` with the GIL released and hands it back as one plane
//! `Subject` (`datasets_item`).

use super::super::coils::kspace::Pairing;
use super::super::datasets::coil::CoilMode;
use super::super::datasets::coil_plan::Plan;
use super::super::datasets::index::{Entry, Index};
use super::super::datasets::kspace_h5;
use super::super::sample::Meta;
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::datasets_item::{Classes, subject};
use super::plane::{err, torch_dtype};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyTuple};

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
        let pairing = text("rss_volume_pairing")?.unwrap_or("slice_interleave".into());
        let pairing = Pairing::parse(&pairing).map_err(err)?;
        let coil = match text("coil_processing_mode")?.as_deref().unwrap_or("none") {
            "composable" => {
                let axis = |k: &str| {
                    text(k)?.ok_or_else(|| PyValueError::new_err(format!("coil plan: {k} missing")))
                };
                let (c, d, ch) = (
                    axis("coil_combine")?,
                    axis("coil_domain")?,
                    axis("coil_channels")?,
                );
                CoilMode::Plan(Plan::parse(&c, &d, &ch, pairing).map_err(err)?)
            }
            mode => CoilMode::parse(mode, pairing).map_err(err)?,
        };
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

    /// Item `i` as a plane `Subject` of `subject_cls` with `image_cls` images (`datasets_item`).
    fn get<'py>(
        &self,
        py: Python<'py>,
        i: usize,
        image_cls: Bound<'py, PyAny>,
        subject_cls: Bound<'py, PyAny>,
        reader: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let e = self.index.entry(i).map_err(err)?;
        let item = py
            .detach(|| kspace_h5::item(e, self.coil, &self.plan))
            .map_err(err)?;
        let classes = Classes {
            image: image_cls,
            subject: subject_cls,
            reader,
        };
        subject(py, item, &classes)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DatasetIndex>()
}
