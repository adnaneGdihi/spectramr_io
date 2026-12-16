//! The NIfTI bindings. Everything goes through the shared reader mechanism except one fast path:
//! a whole unscaled `.nii.gz` is inflated straight into the numpy buffer it is returned in.

use super::alloc::zeros;
use super::core::convert::swap_in_place;
use super::core::error::Error;
use super::core::nifti_bytes;
use super::core::nifti_data::{self, Input, Opened, Want};
use super::core::nifti_header;
use super::core::reader::Reader;
use super::core::volume_gather::Pick;
use super::read::{Record, dict, fill_new, read_src_out, record, selector, to_py};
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
fn read_gz<'py>(
    py: Python<'py>,
    file: &File,
    sel: &Pick,
    want: Want,
) -> PyResult<Option<Record<'py>>> {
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
    let opened = nifti_data::plan_stream(&bytes[..wrote], sel)
        .and_then(|o| o.with_want(want))
        .map_err(err)?;
    let meta = dict(py, &opened.attrs().map_err(err)?)?;
    let range = opened.byte_range();
    let size = opened.header.dtype.size();
    if opened.scaling.is_none()
        && want == Want::Native
        && sel.is_all()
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
    sel: &Pick,
    want: Want,
) -> PyResult<Record<'py>> {
    let data = buf.as_bytes();
    let (opened, stream) = py
        .detach(|| {
            let (opened, stream) = nifti_bytes::open_bytes(data, sel)?;
            Ok((opened.with_want(want)?, stream))
        })
        .map_err(err)?;
    let meta = dict(py, &opened.attrs().map_err(err)?)?;
    let (array, ()) = fill_new(py, Opened::FORMAT, &opened.layout(), |out| {
        opened.fill_from(&stream, out)
    })?;
    Ok((array, meta))
}

/// `dtype` as a [`Want`]: None, "float32" or "float64"; any other value raises.
fn want_of(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Want> {
    let Some(d) = dtype.filter(|d| !d.is_none()) else {
        return Ok(Want::Native);
    };
    match d.extract::<String>() {
        Ok(name) => Want::parse(Some(&name)).map_err(err),
        Err(_) => Err(PyTypeError::new_err(format!(
            "dtype must be None, \"float32\" or \"float64\"; got {}",
            d.repr().map_or_else(|_| "?".into(), |r| r.to_string())
        ))),
    }
}

/// `(array, metadata)` for a `.nii`/`.nii.gz` path, or for an in-memory image (`bytes`,
/// `bytearray`, `memoryview`; gzip accepted). `selector` is NumPy basic indexing of the on-disk
/// axes, as nibabel's `dataobj[selector]`: None, an int, a slice, Ellipsis or a tuple of those.
/// `dtype` None returns float32 when the header scales and the stored dtype otherwise; "float32"
/// or "float64" return that float as `get_fdata(dtype=...)` does. Metadata keys: affine (4x4
/// float64, nibabel's best affine), spacing, disk_dtype, scl_slope/scl_inter (header values),
/// scaling_applied, shape_on_disk, output_dtype (the returned array's dtype).
#[pyfunction]
#[pyo3(signature = (src, selector=None, dtype=None))]
fn read_nifti<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    dtype: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    let sel = Pick::from_selector(&self::selector(selector, None)).map_err(err)?;
    let want = want_of(dtype)?;
    if let Some(buf) = buffer_of(src)? {
        return read_buffer(py, &buf, &sel, want);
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
        .detach(|| nifti_data::read_input(&path, &sel))
        .map_err(err)?;
    if let Input::Gz(gz) = &input
        && sel.is_all()
        && let Some(found) = read_gz(py, gz, &sel, want)?
    {
        return Ok(found);
    }
    let opened = py
        .detach(|| nifti_data::open(input, &sel))
        .and_then(|o| o.with_want(want))
        .map_err(err)?;
    record(py, opened)
}

/// [`read_nifti`] into a caller-owned array: it must have exactly the output shape and dtype
/// (`dtype` if given, else float32 when scaled, else the stored dtype) and be Fortran-contiguous
/// and writeable, e.g. `torch.empty(shape[::-1], pin_memory=True).numpy().T`. Returns the
/// metadata dict.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None, dtype=None))]
fn read_nifti_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    dtype: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = Pick::from_selector(&self::selector(selector, None)).map_err(err)?;
    let want = want_of(dtype)?;
    let src = py
        .detach(|| nifti_data::open(nifti_data::read_input(&path, &sel)?, &sel))
        .and_then(|o| o.with_want(want))
        .map_err(err)?;
    read_src_out(py, src, out, PyTypeError::new_err)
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
