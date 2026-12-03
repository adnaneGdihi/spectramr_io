//! Python bindings of the HDF5 reader. The record dict mirrors `readers/hdf5.py`'s `RawRecord.attrs`;
//! h5py stays the oracle (native/tests/test_hdf5.py).

use super::hdf5::{self, Elem, Error, Plan};
use super::hdf5_attrs_py::{record, with_elem};
use super::hdf5_data::{self, Dim};
use super::py_alloc::{as_bytes, zeros};
use hdf5_reader::Attribute;
use numpy::{Complex32, Complex64, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyNotImplementedError, PyOSError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PySlice, PyTuple};
use std::path::PathBuf;
use std::sync::Arc;

fn py_err(e: Error) -> PyErr {
    match e {
        Error::Index(m) => PyIndexError::new_err(m),
        Error::Key(m) => PyKeyError::new_err(m),
        Error::Value(m) => PyValueError::new_err(m),
        Error::Unsupported(m) => PyNotImplementedError::new_err(format!("native hdf5 reader: {m}")),
        Error::Io(m) => PyOSError::new_err(m),
    }
}

/// A basic NumPy index (int, unit-step slice, Ellipsis, or a tuple of them) as a box selection
/// and the output shape. Negative ints count from the end, as in h5py; outside `[-n, n)` raises.
fn selection(sel: Option<&Bound<'_, PyAny>>, shape: &[u64]) -> PyResult<(Vec<Dim>, Vec<usize>)> {
    let mut items: Vec<Bound<'_, PyAny>> = match sel {
        None => Vec::new(),
        Some(s) => match s.cast::<PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) => vec![s.clone()],
        },
    };
    let ndim = shape.len();
    if let Some(p) = items.iter().position(|i| i.is_instance_of::<PyEllipsis>()) {
        let rest = items.split_off(p + 1);
        items.pop();
        if rest.iter().any(|i| i.is_instance_of::<PyEllipsis>()) {
            return Err(PyIndexError::new_err(
                "an index can only have a single ellipsis",
            ));
        }
        let fill = (ndim + 1).saturating_sub(items.len() + rest.len() + 1);
        let py = rest
            .first()
            .or(sel)
            .map(|b| b.py())
            .ok_or_else(|| PyIndexError::new_err("ellipsis"))?;
        items.extend((0..fill).map(|_| PySlice::full(py).into_any()));
        items.extend(rest);
    }
    if items.len() > ndim {
        return Err(PyIndexError::new_err(format!(
            "too many indices: {} for {ndim} axes",
            items.len()
        )));
    }
    let (mut dims, mut out) = (Vec::with_capacity(ndim), Vec::with_capacity(ndim));
    for (k, &n) in shape.iter().enumerate() {
        let Some(item) = items.get(k) else {
            dims.push(Dim { start: 0, count: n });
            out.push(n as usize);
            continue;
        };
        if item.is_instance_of::<PyInt>() && !item.is_instance_of::<PyBool>() {
            let i: i64 = item.extract()?;
            let at = if i < 0 {
                i.checked_add_unsigned(n)
            } else {
                Some(i)
            };
            let Some(at) = at.filter(|&a| a >= 0 && (a as u64) < n) else {
                return Err(PyIndexError::new_err(format!(
                    "index {i} is outside [-{n}, {n}) on axis {k} ({n} entries)"
                )));
            };
            dims.push(Dim {
                start: at as u64,
                count: 1,
            });
        } else if let Ok(s) = item.cast::<PySlice>() {
            let ind = s.indices(n as isize)?;
            if ind.step != 1 {
                return Err(PyValueError::new_err(format!(
                    "axis {k}: only unit-step slices are read natively"
                )));
            }
            let count = (ind.stop - ind.start).max(0) as u64;
            dims.push(Dim {
                start: if count == 0 { 0 } else { ind.start as u64 },
                count,
            });
            out.push(count as usize);
        } else {
            return Err(PyTypeError::new_err(format!(
                "axis {k}: index must be an int or a slice, got {item}"
            )));
        }
    }
    Ok((dims, out))
}

fn prepare(
    py: Python<'_>,
    path: PathBuf,
    dataset: Option<&str>,
) -> PyResult<(Arc<hdf5::Open>, Arc<Plan>, Vec<Attribute>)> {
    let p = path
        .to_str()
        .ok_or_else(|| PyValueError::new_err("path is not valid UTF-8"))?
        .to_owned();
    py.detach(|| {
        let open = hdf5::open(&p)?;
        let plan = open.plan(&p, dataset)?;
        let file_attrs = open.file_attrs()?;
        Ok((open, plan, file_attrs))
    })
    .map_err(py_err)
}

/// `(array, record)`: the selection of `dataset` (the file's only dataset when `None`).
#[pyfunction]
#[pyo3(signature = (path, dataset=None, selector=None))]
fn read_hdf5<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    selector: Option<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let (open, plan, file_attrs) = prepare(py, path, dataset)?;
    let (dims, shape) = selection(selector.as_ref(), &plan.shape)?;
    let arr = with_elem!(plan.elem, T => {
        // `read` writes every byte of the array or fails, and a failure drops it unread.
        let arr = zeros::<T>(py, &shape, false)?;
        let bytes = as_bytes(unsafe { arr.as_slice_mut() }?);
        py.detach(|| hdf5_data::read(&open.file, &plan, &dims, bytes)).map_err(py_err)?;
        arr.into_any()
    });
    Ok((arr, record(py, &plan, &file_attrs)?))
}

/// Reads the selection into `out` (C-contiguous, writeable, exact shape and dtype); returns the record.
#[pyfunction]
#[pyo3(signature = (path, dataset, out, selector=None))]
fn read_hdf5_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    out: Bound<'py, PyAny>,
    selector: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (open, plan, file_attrs) = prepare(py, path, dataset)?;
    let (dims, shape) = selection(selector.as_ref(), &plan.shape)?;
    with_elem!(plan.elem, T => {
        let want = numpy::dtype::<T>(py);
        let arr = out.cast::<PyArrayDyn<T>>().map_err(|_| PyValueError::new_err(format!(
            "out must be a numpy array of dtype {want}; the dataset is {want} {shape:?}")))?;
        if arr.shape() != shape.as_slice() {
            return Err(PyValueError::new_err(format!(
                "out is {:?} {want}; the selection is {shape:?} {want}", arr.shape())));
        }
        let mut rw = arr.try_readwrite().map_err(|e| PyValueError::new_err(format!("out is not writeable: {e}")))?;
        let s = rw.as_slice_mut().map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
        let bytes = as_bytes(s);
        py.detach(|| hdf5_data::read(&open.file, &plan, &dims, bytes)).map_err(py_err)?;
    });
    record(py, &plan, &file_attrs)
}

/// Closes every cached handle of this process.
#[pyfunction]
fn hdf5_close_all() {
    hdf5::close_all();
}

/// Number of HDF5 files this process holds open.
#[pyfunction]
fn hdf5_open_files() -> usize {
    hdf5::open_count()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_hdf5, m)?)?;
    m.add_function(wrap_pyfunction!(read_hdf5_into, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_close_all, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_open_files, m)?)?;
    m.add("HDF5_MAX_OPEN_FILES", hdf5::max_open())
}
