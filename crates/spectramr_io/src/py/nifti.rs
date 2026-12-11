//! The NIfTI bindings. Everything goes through the shared reader mechanism except one fast path:
//! a whole unscaled `.nii.gz` is inflated straight into the numpy buffer it is returned in.

use super::alloc::zeros;
use super::core::convert::swap_in_place;
use super::core::error::Error;
use super::core::nifti_bytes;
use super::core::nifti_data::{self, Input, Opened, Select};
use super::core::nifti_header;
use super::core::reader::Reader;
use super::core::volume_select::from_selector;
use super::read::{Record, dict, fill_new, read_out, record, selector, to_py};
use numpy::PyArrayMethods;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyMemoryView, PySlice, PyTuple};
use std::fs::File;
use std::path::PathBuf;

fn err(e: Error) -> PyErr {
    to_py(Opened::FORMAT, e)
}

/// Whole-volume gzip fast path: libdeflate inflates straight into one numpy byte buffer, then a
/// typed view of the voxels is returned (unscaled) or the volume is decoded from it. A fresh
/// temporary plus a fresh output costs two buffers of first-touch page faults per call; one
/// buffer, reused by the allocator call after call, costs none. `None` unless ISIZE is exactly
/// the size the header declares (so the file never sizes the buffer on its own word) and the
/// stream is one member of that size; the caller then takes the streaming path.
fn read_gz<'py>(py: Python<'py>, file: &File, sel: Select) -> PyResult<Option<Record<'py>>> {
    // Decided from the header and the last four bytes, before the file is read: a multi-member
    // or padded file fails this test and must not pay for a whole read it then discards.
    let (end, n) = py
        .detach(|| Ok((nifti_data::gz_end(file, sel)?, nifti_data::gz_isize(file)?)))
        .map_err(err)?;
    if end != n {
        return Ok(None);
    }
    let gz = py.detach(|| nifti_data::read_all(file)).map_err(err)?;
    let gz = gz.as_slice();
    let buf = zeros::<u8>(py, &[n], false)?;
    // SAFETY: a fresh, zero-filled array no other reference sees while `bytes` is live.
    let bytes = unsafe { std::slice::from_raw_parts_mut(buf.data(), n) };
    let Some(wrote) = py
        .detach(|| nifti_data::inflate_into(gz, bytes))
        .map_err(err)?
    else {
        return Ok(None);
    };
    let opened = nifti_data::plan_stream(&bytes[..wrote], sel).map_err(err)?;
    let meta = dict(py, &opened.attrs().map_err(err)?)?;
    let range = opened.byte_range();
    let size = opened.header.dtype.size();
    if opened.scaling.is_none()
        && sel == Select::All
        && (buf.data() as usize + range.start).is_multiple_of(size)
    {
        if opened.swap_needed() {
            let unit = opened.header.dtype.swap_unit();
            py.detach(|| swap_in_place(&mut bytes[range.clone()], unit));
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
    let (array, ()) = fill_new(py, Opened::FORMAT, &opened.layout(), |out| {
        opened.fill_from(stream, out)
    })?;
    Ok(Some((array, meta)))
}

/// `src` as bytes when it is a buffer (`bytes`, `bytearray`, `memoryview`), else `None`.
fn buffer_of<'py>(src: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if let Ok(b) = src.cast::<PyBytes>() {
        return Ok(Some(b.clone()));
    }
    if src.is_instance_of::<PyByteArray>() || src.is_instance_of::<PyMemoryView>() {
        let bytes = src
            .py()
            .import("builtins")?
            .getattr("bytes")?
            .call1((src,))?;
        return Ok(Some(bytes.cast_into::<PyBytes>()?));
    }
    Ok(None)
}

/// [`read_nifti`] of an in-memory `.nii` (or gzipped `.nii`) image.
fn read_buffer<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyBytes>,
    sel: Select,
) -> PyResult<Record<'py>> {
    let data = buf.as_bytes();
    let (opened, stream) = py
        .detach(|| nifti_bytes::open_bytes(data, sel))
        .map_err(err)?;
    let meta = dict(py, &opened.attrs().map_err(err)?)?;
    let (array, ()) = fill_new(py, Opened::FORMAT, &opened.layout(), |out| {
        opened.fill_from(&stream, out)
    })?;
    Ok((array, meta))
}

/// `(array, metadata)` for a `.nii`/`.nii.gz` path, or for an in-memory image (`bytes`,
/// `bytearray`, `memoryview`; gzip accepted); `selector` is None, () or `(Ellipsis, k)`.
/// Metadata keys: affine (4x4 float64, nibabel's best affine), spacing, disk_dtype,
/// scl_slope/scl_inter (header values), scaling_applied, shape_on_disk.
#[pyfunction]
#[pyo3(signature = (src, selector=None))]
fn read_nifti<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    let sel = from_selector(&self::selector(selector, None)).map_err(err)?;
    if let Some(buf) = buffer_of(src)? {
        return read_buffer(py, &buf, sel);
    }
    let path: PathBuf = src.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "src must be a path or a bytes-like buffer, not {}",
            src.get_type()
                .name()
                .map_or_else(|_| "?".into(), |n| n.to_string())
        ))
    })?;
    let input = py
        .detach(|| nifti_data::read_input(&path, sel))
        .map_err(err)?;
    if let Input::Gz(gz) = &input
        && sel == Select::All
        && let Some(found) = read_gz(py, gz, sel)?
    {
        return Ok(found);
    }
    record(py, py.detach(|| nifti_data::open(input, sel)).map_err(err)?)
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
    let sel = self::selector(selector, None);
    read_out::<Opened>(py, &path, &sel, out, PyTypeError::new_err)
}

/// The attrs [`read_nifti`] returns, from the header alone (`core/nifti_header.rs`); a `.hdr`
/// path reads the header of a pair.
#[pyfunction]
fn read_nifti_header<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let attrs = py.detach(|| nifti_header::header(&path)).map_err(err)?;
    dict(py, &attrs)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_nifti_header, m)?)?;
    m.add_function(wrap_pyfunction!(read_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(read_nifti_into, m)?)?;
    Ok(())
}
