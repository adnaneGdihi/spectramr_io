//! Python surface of the DICOM reader: `read_dicom` and `read_dicom_into`, GIL released while
//! headers are parsed and slices decode.

use super::dicom::{Ax, Error, Kind};
use super::dicom_pixels::Sample;
use super::dicom_plan::{OutKind, Plan, fill, plan};
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PySlice, PyTuple};
use std::path::PathBuf;

fn py_err(e: Error) -> PyErr {
    match e {
        Error::Index(m) => PyIndexError::new_err(m),
        Error::Value(m) => PyValueError::new_err(m),
    }
}

fn selector(sel: Option<&Bound<'_, PyTuple>>) -> PyResult<Vec<Ax>> {
    let Some(sel) = sel else { return Ok(vec![]) };
    sel.iter()
        .map(|item| {
            if item.is(PyEllipsis::get(item.py())) {
                Ok(Ax::Ellipsis)
            } else if let Ok(s) = item.cast::<PySlice>() {
                let part = |n: &str| s.getattr(n)?.extract::<Option<isize>>();
                Ok(Ax::Slice(part("start")?, part("stop")?, part("step")?))
            } else if item.is_instance_of::<PyBool>() {
                Err(PyTypeError::new_err(
                    "a DICOM selector takes ints and slices, not bools",
                ))
            } else {
                item.extract::<isize>().map(Ax::Int).map_err(|_| {
                    PyTypeError::new_err(format!(
                        "a DICOM selector takes ints, slices and one Ellipsis; got {item:?}"
                    ))
                })
            }
        })
        .collect()
}

fn dtype_str(kind: Kind, big: bool) -> String {
    let Kind(size, signed) = kind;
    format!(
        "{}{}{size}",
        if big { '>' } else { '<' },
        if signed { 'i' } else { 'u' }
    )
}

fn out_dtype(p: &Plan) -> String {
    match p.out {
        OutKind::F64 => "float64".into(),
        OutKind::Raw(k) => dtype_str(k, false),
    }
}

/// The facade's `RawRecord.attrs`, reference dataset = first picked file.
fn attrs<'py>(py: Python<'py>, p: &Plan) -> PyResult<Bound<'py, PyDict>> {
    let np = py.import("numpy")?;
    let r = p.reference();
    let (slope, inter) = (r.slope.unwrap_or(1.0), r.inter.unwrap_or(0.0));
    let d = PyDict::new(py);
    d.set_item("source_format", "dicom")?;
    d.set_item("shape_on_disk", PyTuple::new(py, &p.shape_on_disk)?)?;
    d.set_item(
        "disk_dtype",
        np.getattr("dtype")?
            .call1((dtype_str(r.kind(), r.big_endian()),))?,
    )?;
    let affine = match p.affine {
        Some(a) => Some(
            np.getattr("array")?
                .call1((a.map(|row| row.to_vec()).to_vec(),))?,
        ),
        None => None,
    };
    d.set_item("affine", affine)?;
    d.set_item("spacing", p.spacing)?;
    d.set_item("scl_slope", slope)?;
    d.set_item("scl_inter", inter)?;
    d.set_item("scaling_applied", (slope, inter) != (1.0, 0.0))?;
    d.set_item("series_instance_uid", &r.series_uid)?;
    Ok(d)
}

fn new_filled<'py, T: Sample + Element>(py: Python<'py>, p: &Plan) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: `fill` writes every element before the array is returned; on error it is dropped.
    let arr = unsafe { PyArrayDyn::<T>::new(py, p.out_shape.as_slice(), false) };
    {
        let mut w = arr.readwrite();
        let dst = w
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| fill(p, dst)).map_err(py_err)?;
    }
    Ok(arr.into_any())
}

fn fill_out<T: Sample + Element>(py: Python<'_>, p: &Plan, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let mismatch = || {
        PyValueError::new_err(format!(
            "out must be a writable C-contiguous {} array of shape {:?}; got {}",
            out_dtype(p),
            p.out_shape,
            out.getattr("__array_interface__")
                .map_or("a non-array".into(), |i| i.to_string())
        ))
    };
    let mut w = out
        .extract::<PyReadwriteArrayDyn<'_, T>>()
        .map_err(|_| mismatch())?;
    if w.shape() != p.out_shape.as_slice() {
        return Err(mismatch());
    }
    let dst = w.as_slice_mut().map_err(|_| mismatch())?;
    py.detach(|| fill(p, dst)).map_err(py_err)
}

macro_rules! by_kind {
    ($p:expr, $f:ident, $($arg:expr),*) => {
        match $p.out {
            OutKind::F64 => $f::<f64>($($arg),*),
            OutKind::Raw(Kind(1, false)) => $f::<u8>($($arg),*),
            OutKind::Raw(Kind(1, true)) => $f::<i8>($($arg),*),
            OutKind::Raw(Kind(2, false)) => $f::<u16>($($arg),*),
            OutKind::Raw(Kind(2, true)) => $f::<i16>($($arg),*),
            OutKind::Raw(Kind(_, false)) => $f::<u32>($($arg),*),
            OutKind::Raw(Kind(_, true)) => $f::<i32>($($arg),*),
        }
    };
}

/// `(array, attrs)` for a DICOM file or a series directory ordered by InstanceNumber.
///
/// The array is pydicom's `pixel_array` after `apply_rescale` (float64 when RescaleSlope and
/// RescaleIntercept are both present), indexed by `selector` (ints, slices; Ellipsis on a file).
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_dicom<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<Bound<'py, PyTuple>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let index = self::selector(selector.as_ref())?;
    let p = py.detach(|| plan(&path, &index)).map_err(py_err)?;
    let arr = by_kind!(p, new_filled, py, &p)?;
    Ok((arr, attrs(py, &p)?))
}

/// [`read_dicom`] decoded straight into `out`, which must already have the selection's shape
/// and dtype; returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_dicom_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: Bound<'py, PyAny>,
    selector: Option<Bound<'py, PyTuple>>,
) -> PyResult<Bound<'py, PyDict>> {
    let index = self::selector(selector.as_ref())?;
    let p = py.detach(|| plan(&path, &index)).map_err(py_err)?;
    by_kind!(p, fill_out, py, &p, &out)?;
    attrs(py, &p)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(read_dicom_into, m)?)?;
    Ok(())
}
