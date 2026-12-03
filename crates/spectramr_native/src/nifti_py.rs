//! Python bindings of the NIfTI reader (see `nifti.rs` for the header semantics). The array is in
//! on-disk axis order and Fortran layout, native-endian; float32 when the header scales it,
//! otherwise the stored dtype. The GIL is released for file I/O, inflate and decoding.

use super::nifti::{DType, NiftiError};
use super::nifti_data::{self, Input, Opened, Select};
use super::nifti_kernels::swap_in_place;
use super::py_alloc::{as_bytes, zeros};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PySlice, PyTuple};
use std::path::PathBuf;

fn to_py(e: NiftiError) -> PyErr {
    match e {
        NiftiError::Io(e) => PyOSError::new_err(e.to_string()),
        NiftiError::Format(m) => PyValueError::new_err(m),
        NiftiError::Index(m) => PyIndexError::new_err(m),
    }
}

/// `None` or `()` reads the volume; `(Ellipsis, k)` reads index `k` of the last axis.
fn selector(sel: Option<&Bound<'_, PyAny>>) -> PyResult<Select> {
    let bad = |s: &Bound<'_, PyAny>| {
        PyValueError::new_err(format!(
            "selector must be None, () or (Ellipsis, int); got {}",
            s.repr().map_or_else(|_| "?".into(), |r| r.to_string())
        ))
    };
    let Some(s) = sel.filter(|s| !s.is_none()) else {
        return Ok(Select::All);
    };
    let t = s.cast::<PyTuple>().map_err(|_| bad(s))?;
    match t.len() {
        0 => Ok(Select::All),
        2 if t.get_item(0)?.is_instance_of::<PyEllipsis>()
            && !t.get_item(1)?.is_instance_of::<PyBool>() =>
        {
            t.get_item(1)?
                .extract::<i64>()
                .map(Select::Last)
                .map_err(|_| bad(s))
        }
        _ => Err(bad(s)),
    }
}

macro_rules! with_dtype {
    ($dt:expr, $t:ident => $body:expr) => {
        match $dt {
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
        }
    };
}

fn metadata<'py>(py: Python<'py>, o: &Opened) -> PyResult<Bound<'py, PyDict>> {
    let h = &o.header;
    let affine = h.affine().map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item(
        "affine",
        PyArray1::from_iter(py, affine.into_iter().flatten()).reshape([4, 4])?,
    )?;
    d.set_item("spacing", PyTuple::new(py, h.spacing())?)?;
    d.set_item("disk_dtype", h.dtype.name())?;
    d.set_item("scl_slope", h.scl_slope)?;
    d.set_item("scl_inter", h.scl_inter)?;
    d.set_item("scaling_applied", o.scaling.is_some())?;
    d.set_item("shape_on_disk", PyTuple::new(py, &h.dims)?)?;
    Ok(d)
}

/// A fresh Fortran array of `dt` and `shape`, written by `fill` with the GIL released.
fn new_filled<'py>(
    py: Python<'py>,
    dt: DType,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]) -> Result<(), NiftiError> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    with_dtype!(dt, T => {
        let a = zeros::<T>(py, shape, true)?;
        {
            let mut rw = a.try_readwrite().map_err(|e| PyValueError::new_err(e.to_string()))?;
            let s = rw.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
            let bytes = as_bytes(s);
            py.detach(|| fill(bytes)).map_err(to_py)?;
        }
        Ok(a.into_any())
    })
}

/// gzip fast path: inflate straight into one numpy byte buffer sized by ISIZE, then return a
/// typed view of the voxels (unscaled whole volume) or decode the selection from it. A fresh
/// temporary plus a fresh output costs two buffers of first-touch page faults per call; one
/// buffer, reused by the allocator call after call, costs none. `None` when ISIZE is not the
/// stream's size (multi-member), so the caller takes the growing-buffer path.
fn read_gz<'py>(
    py: Python<'py>,
    gz: &[u8],
    sel: Select,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyDict>)>> {
    // ISIZE is file-controlled; DEFLATE expands at most 1032:1, so a larger claim is corrupt.
    let n = nifti_data::isize_hint(gz);
    if n < 348 || n > gz.len().saturating_mul(1032) {
        return Ok(None);
    }
    let buf = zeros::<u8>(py, &[n], false)?;
    // SAFETY: a fresh, zero-filled array no other reference sees while `bytes` is live.
    let bytes = unsafe { std::slice::from_raw_parts_mut(buf.data(), n) };
    let Some(wrote) = py
        .detach(|| nifti_data::inflate_into(gz, bytes))
        .map_err(to_py)?
    else {
        return Ok(None);
    };
    let opened = nifti_data::plan_stream(&bytes[..wrote], sel).map_err(to_py)?;
    let meta = metadata(py, &opened)?;
    let range = opened.byte_range();
    let size = opened.header.dtype.size();
    if opened.scaling.is_none()
        && sel == Select::All
        && (buf.data() as usize + range.start).is_multiple_of(size)
    {
        if opened.swap_needed() {
            py.detach(|| swap_in_place(&mut bytes[range.clone()], size));
        }
        let kw = PyDict::new(py);
        kw.set_item("order", "F")?;
        let view = buf
            .get_item(PySlice::new(
                py,
                range.start as isize,
                range.end as isize,
                1,
            ))?
            .call_method1("view", (opened.header.dtype.name(),))?
            .call_method(
                "reshape",
                (PyTuple::new(py, &opened.out_shape)?,),
                Some(&kw),
            )?;
        return Ok(Some((view, meta)));
    }
    let stream = &bytes[..wrote];
    let array = new_filled(py, opened.out_dtype(), &opened.out_shape, |out| {
        opened.fill_from(stream, out)
    })?;
    Ok(Some((array, meta)))
}

/// `(array, metadata)` for a `.nii`/`.nii.gz`; `selector` is None, () or `(Ellipsis, k)`.
/// Metadata keys: affine (4x4 float64, nibabel's best affine), spacing, disk_dtype,
/// scl_slope/scl_inter (header values), scaling_applied, shape_on_disk.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_nifti<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let sel = self::selector(selector)?;
    let input = py.detach(|| nifti_data::read_input(&path)).map_err(to_py)?;
    if let Input::Gz(gz) = &input
        && let Some(found) = read_gz(py, gz, sel)?
    {
        return Ok(found);
    }
    let opened = py.detach(|| nifti_data::open(input, sel)).map_err(to_py)?;
    let meta = metadata(py, &opened)?;
    let (dt, shape) = (opened.out_dtype(), opened.out_shape.clone());
    let array = new_filled(py, dt, &shape, |out| opened.fill(out))?;
    Ok((array, meta))
}

/// [`read_nifti`] into a caller-owned array: it must have exactly the output shape and dtype
/// (float32 when scaled, else the stored dtype) and be Fortran-contiguous and writeable, e.g.
/// `torch.empty(shape[::-1], pin_memory=True).numpy().T`. Returns the metadata dict.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_nifti_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector)?;
    let input = py.detach(|| nifti_data::read_input(&path)).map_err(to_py)?;
    let opened = py.detach(|| nifti_data::open(input, sel)).map_err(to_py)?;
    let meta = metadata(py, &opened)?;
    let dt = opened.out_dtype();
    let shape = opened.out_shape.clone();
    with_dtype!(dt, T => {
        let a = out.cast::<PyArrayDyn<T>>().map_err(|_| {
            PyTypeError::new_err(format!("out must be a numpy array of dtype {}", dt.name()))
        })?;
        if a.shape() != shape.as_slice() {
            return Err(PyValueError::new_err(format!(
                "shape mismatch: file selection {shape:?} vs out {:?}", a.shape()
            )));
        }
        if !a.is_fortran_contiguous() {
            return Err(PyValueError::new_err(
                "out must be Fortran-contiguous (on-disk axis order, e.g. a C buffer's .T)",
            ));
        }
        let mut rw = a.try_readwrite().map_err(|e| PyValueError::new_err(format!("out: {e}")))?;
        let s = rw.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bytes = as_bytes(s);
        py.detach(|| opened.fill(bytes)).map_err(to_py)?;
    });
    Ok(meta)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(read_nifti_into, m)?)?;
    Ok(())
}
