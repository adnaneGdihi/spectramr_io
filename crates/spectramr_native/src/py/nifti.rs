//! The NIfTI bindings. Everything goes through the shared reader mechanism except one fast path:
//! a whole unscaled `.nii.gz` is inflated straight into the numpy buffer it is returned in.

use super::alloc::zeros;
use super::core::convert::swap_in_place;
use super::core::error::Error;
use super::core::nifti_data::{self, Input, Opened, Select};
use super::core::reader::Reader;
use super::core::volume_select::from_selector;
use super::read::{Record, dict, fill_new, read_out, record, selector, to_py};
use numpy::PyArrayMethods;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};
use std::path::PathBuf;

fn err(e: Error) -> PyErr {
    to_py(Opened::FORMAT, e)
}

/// gzip fast path: inflate straight into one numpy byte buffer sized by ISIZE, then return a
/// typed view of the voxels (unscaled whole volume) or decode the selection from it. A fresh
/// temporary plus a fresh output costs two buffers of first-touch page faults per call; one
/// buffer, reused by the allocator call after call, costs none. `None` when ISIZE is not the
/// stream's size (multi-member), so the caller takes the growing-buffer path.
fn read_gz<'py>(py: Python<'py>, gz: &[u8], sel: Select) -> PyResult<Option<Record<'py>>> {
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

/// `(array, metadata)` for a `.nii`/`.nii.gz`; `selector` is None, () or `(Ellipsis, k)`.
/// Metadata keys: affine (4x4 float64, nibabel's best affine), spacing, disk_dtype,
/// scl_slope/scl_inter (header values), scaling_applied, shape_on_disk.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_nifti<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    let sel = from_selector(&self::selector(selector, None)).map_err(err)?;
    let input = py.detach(|| nifti_data::read_input(&path)).map_err(err)?;
    if let Input::Gz(gz) = &input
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(read_nifti_into, m)?)?;
    Ok(())
}
