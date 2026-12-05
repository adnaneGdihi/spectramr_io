//! Bindings of the movement kernels (`kernels/math`: crop, pad, flip, permute, stack,
//! crop-or-pad) over the nine plane dtypes. Each takes `x` and the caller's `out` (C-contiguous,
//! same dtype, not overlapping), checks `out`'s shape against the one the op produces, and runs
//! with the GIL released. They exist for the parity tests; production wiring is a later phase.

use super::super::core::reader::{Sample, as_bytes, as_bytes_mut};
use super::super::kernels::math::crop_or_pad::Plan;
use super::super::kernels::math::fill::{Fill, fill_for};
use super::super::kernels::math::pad::{PadMode, crop_maps, flip_maps, pad_maps};
use super::super::kernels::math::permute::{permute_into, permuted_shape};
use super::super::kernels::math::stack::stack_into;
use super::super::transforms::spatial;
use super::plane::{
    Six, by_dtype, err, no_overlap, pairs, same_dtype, shape_of, threads_of, with_io,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyString};

fn want_shape(out: &[usize], want: &[usize]) -> PyResult<()> {
    if out != want {
        return Err(PyValueError::new_err(format!(
            "out has shape {out:?}, the result is {want:?}"
        )));
    }
    Ok(())
}

/// The movement ops' one body: `out = gather(x, maps)` over the elements' bytes
/// (`transforms::spatial::gather_bytes`, which the tensor entries `plane_*` run too).
fn gather<T: Sample + numpy::Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    maps: impl FnOnce(&[usize], &[T]) -> PyResult<(Vec<Vec<isize>>, T)>,
) -> PyResult<()> {
    with_io!(T, x, out, |src, dst, shape| {
        let (maps, fill) = maps(&shape, src)?;
        want_shape(&shape_of(out)?, &spatial::out_shape(&maps))?;
        let t = threads_of(None)?;
        let size = std::mem::size_of::<T>();
        let fill = as_bytes(std::slice::from_ref(&fill)).to_vec();
        let (s, d) = (as_bytes(src), as_bytes_mut(dst));
        py.detach(|| spatial::gather_bytes(s, size, &shape, &maps, &fill, d, t))
            .map_err(err)
    })
}

/// `x[start[0]:start[0]+out.shape[0], ...]` into `out`.
#[pyfunction]
fn crop_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    start: Vec<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let size = shape_of(out)?;
    by_dtype!(same_dtype(py, x, out)?, T => gather::<T>(py, x, out, |shape, _| {
        Ok((crop_maps(shape, &start, &size).map_err(err)?, T::default()))
    }))
}

/// A Python padding mode: a name, or a number (a constant fill).
fn mode_of(mode: &Bound<'_, PyAny>, value: f64) -> PyResult<(PadMode, f64)> {
    if mode.is_instance_of::<PyString>() {
        let m = PadMode::parse(&mode.extract::<String>()?).map_err(err)?;
        // The string "constant" is numpy's default fill, 0, whatever `value` says.
        return Ok((m, if m == PadMode::Constant { 0.0 } else { value }));
    }
    if mode.is_instance_of::<PyFloat>() || mode.is_instance_of::<PyInt>() {
        return Ok((PadMode::Constant, mode.extract::<f64>()?));
    }
    if mode.is_callable() {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "a callable padding mode runs Python per call; it is not implemented natively",
        ));
    }
    Err(PyTypeError::new_err(format!(
        "padding mode must be a name or a number, got {}",
        mode.repr()?
    )))
}

fn fill_of<T: Fill>(mode: PadMode, value: f64, src: &[T]) -> PyResult<T> {
    let t = super::plane::threads_of(None)?;
    fill_for(mode, value, src, t).map_err(err)
}

/// `np.pad(x, widths, mode)` as `data/volumes/patching.py::pad_image` pads, into `out`.
#[pyfunction]
#[pyo3(signature = (x, out, widths, mode, value=0.0))]
fn pad_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    widths: Vec<(usize, usize)>,
    mode: &Bound<'_, PyAny>,
    value: f64,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let (m, v) = mode_of(mode, value)?;
    by_dtype!(same_dtype(py, x, out)?, T => gather::<T>(py, x, out, |shape, src| {
        Ok((pad_maps(shape, &widths, m).map_err(err)?, fill_of(m, v, src)?))
    }))
}

/// `torch.flip(x, axes)` into `out`.
#[pyfunction]
fn flip_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axes: Vec<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    by_dtype!(same_dtype(py, x, out)?, T => gather::<T>(py, x, out, |shape, _| {
        Ok((flip_maps(shape, &axes).map_err(err)?, T::default()))
    }))
}

/// Apply a plan (pad, then crop) to a `(C, W, H, D)` volume in one pass, into `out`.
#[pyfunction]
#[pyo3(signature = (x, out, padding, cropping, mode, value=0.0))]
fn crop_or_pad_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    padding: Option<Six>,
    cropping: Option<Six>,
    mode: &Bound<'_, PyAny>,
    value: f64,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let (m, v) = mode_of(mode, value)?;
    let plan = Plan {
        padding: pairs(padding),
        cropping: pairs(cropping),
    };
    by_dtype!(same_dtype(py, x, out)?, T => gather::<T>(py, x, out, |shape, src| {
        Ok((plan.maps(shape, m).map_err(err)?, fill_of(m, v, src)?))
    }))
}

/// `x.permute(perm).contiguous()` into `out`.
#[pyfunction]
#[pyo3(name = "permute_into")]
fn permute_into_py(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    perm: Vec<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    by_dtype!(same_dtype(py, x, out)?, T => with_io!(T, x, out, |src, dst, shape| {
        want_shape(&shape_of(out)?, &permuted_shape(&shape, &perm).map_err(err)?)?;
        py.detach(|| permute_into(src, &shape, &perm, dst)).map_err(err)
    }))
}

/// `torch.stack(xs)` into `out` (shape `(len(xs), *xs[0].shape)`), parallel over items.
#[pyfunction]
#[pyo3(name = "stack_into")]
fn stack_into_py(
    py: Python<'_>,
    xs: Vec<Bound<'_, PyAny>>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let first = xs
        .first()
        .ok_or_else(|| PyValueError::new_err("stack expects a non-empty list"))?;
    let shape = shape_of(first)?;
    for (k, x) in xs.iter().enumerate() {
        no_overlap(py, x, out)?;
        same_dtype(py, x, out)?;
        if shape_of(x)? != shape {
            return Err(PyValueError::new_err(format!(
                "stack expects each array to be equal size, but got {shape:?} at entry 0 and {:?} at entry {k}",
                shape_of(x)?
            )));
        }
    }
    let mut want = vec![xs.len()];
    want.extend_from_slice(&shape);
    want_shape(&shape_of(out)?, &want)?;
    by_dtype!(same_dtype(py, first, out)?, T => {
        let rs = xs.iter().map(|x| x.extract::<numpy::PyReadonlyArrayDyn<'_, T>>()).collect::<PyResult<Vec<_>>>()?;
        let srcs = rs.iter().map(|r| super::c_slice("xs[i]", r)).collect::<PyResult<Vec<&[T]>>>()?;
        let mut ow: numpy::PyReadwriteArrayDyn<'_, T> = out.extract()?;
        let dst = super::c_slice_mut("out", &mut ow)?;
        py.detach(|| stack_into(&srcs, dst)).map_err(err)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crop_into, m)?)?;
    m.add_function(wrap_pyfunction!(pad_into, m)?)?;
    m.add_function(wrap_pyfunction!(flip_into, m)?)?;
    m.add_function(wrap_pyfunction!(crop_or_pad_into, m)?)?;
    m.add_function(wrap_pyfunction!(permute_into_py, m)?)?;
    m.add_function(wrap_pyfunction!(stack_into_py, m)?)
}
