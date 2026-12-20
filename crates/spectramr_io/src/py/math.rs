//! Bindings of the movement kernels (`kernels/math`: crop, pad, flip, permute, stack,
//! crop-or-pad) over the plane dtypes numpy names. Each takes `x` and the caller's `out`
//! (C-contiguous, same dtype, not overlapping), checks `out`'s shape against the one the op
//! produces, and runs with the GIL released. `permute_into` alone is parity-only (torch's
//! `permute().contiguous()` is the production path); the rest ship in the production wheel.

use super::super::core::dtype::{BoolByte, cast};
use super::super::core::dtype::{Sample, as_bytes, as_bytes_mut};
#[cfg(feature = "parity")]
use super::super::core::shape::permuted_shape;
use super::super::kernels::math::crop_or_pad::Plan;
use super::super::kernels::math::fill::{Fill, fill_for};
use super::super::kernels::math::gather::gather_bytes;
use super::super::kernels::math::pad::{PadMode, crop_maps, flip_maps, pad_maps};
#[cfg(feature = "parity")]
use super::super::kernels::math::permute::permute_into;
use super::super::kernels::math::stack::stack_threads;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::super::transforms::spatial;
use super::plane::{
    Six, by_dtype, dtype_name, err, mode_of, no_overlap, pairs, same_dtype, shape_of, threads_of,
    with_io,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn want_shape(out: &[usize], want: &[usize]) -> PyResult<()> {
    if out != want {
        return Err(PyValueError::new_err(format!(
            "out has shape {out:?}, the result is {want:?}"
        )));
    }
    Ok(())
}

/// The movement ops' one body: `out = gather(x, maps)` over the elements' bytes
/// (`kernels::math::gather::gather_bytes`, which the tensor entries `plane_*` run too).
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
        py.detach(|| gather_bytes(s, size, &shape, &maps, &fill, d, t))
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
    if dtype_name("x", x)? == "bool" {
        return pad_bool(py, x, out, &widths, m, v);
    }
    by_dtype!(same_dtype(py, x, out)?, T => gather::<T>(py, x, out, |shape, src| {
        Ok((pad_maps(shape, &widths, m).map_err(err)?, fill_of(m, v, src)?))
    }))
}

/// [`pad_into`] on bool data: the bytes gathered as `uint8`, the fill as numpy casts to bool
/// (`v != 0`, a statistic of the 0/1 values).
fn pad_bool<'py>(
    py: Python<'_>,
    x: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    widths: &[(usize, usize)],
    m: PadMode,
    v: f64,
) -> PyResult<()> {
    if dtype_name("out", out)? != "bool" {
        return Err(PyTypeError::new_err(format!(
            "out is {}, x is bool",
            dtype_name("out", out)?
        )));
    }
    let bytes = |a: &Bound<'py, PyAny>| a.call_method1("view", ("uint8",));
    gather::<u8>(py, &bytes(x)?, &bytes(out)?, |shape, src| {
        let b = cast::<BoolByte>(src, src.len()).map_err(err)?;
        Ok((
            pad_maps(shape, widths, m).map_err(err)?,
            fill_of(m, v, b)?.0,
        ))
    })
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
#[cfg(feature = "parity")]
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

/// `torch.stack(xs)` into `out` (shape `(len(xs), *xs[0].shape)`), parallel over items; the
/// entries pass `kernels::math::stack::stackable` first, as every stack in this library does.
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
    let shapes = xs.iter().map(shape_of).collect::<PyResult<Vec<_>>>()?;
    for x in &xs {
        no_overlap(py, x, out)?;
        same_dtype(py, x, out)?;
    }
    stackable(Stacked::Arrays, &[], &shapes).map_err(err)?;
    let mut want = vec![shapes.len()];
    want.extend_from_slice(&shapes[0]);
    want_shape(&shape_of(out)?, &want)?;
    by_dtype!(same_dtype(py, first, out)?, T => {
        let rs = xs.iter().map(|x| x.extract::<numpy::PyReadonlyArrayDyn<'_, T>>()).collect::<PyResult<Vec<_>>>()?;
        let srcs = rs.iter().map(|r| super::c_slice("xs[i]", r).map(as_bytes)).collect::<PyResult<Vec<&[u8]>>>()?;
        let mut ow: numpy::PyReadwriteArrayDyn<'_, T> = out.extract()?;
        let dst = as_bytes_mut(super::c_slice_mut("out", &mut ow)?);
        let t = threads_of(None)?;
        py.detach(|| stack_threads(&srcs, dst, t)).map_err(err)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crop_into, m)?)?;
    m.add_function(wrap_pyfunction!(pad_into, m)?)?;
    m.add_function(wrap_pyfunction!(flip_into, m)?)?;
    m.add_function(wrap_pyfunction!(crop_or_pad_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(permute_into_py, m)?)?;
    m.add_function(wrap_pyfunction!(stack_into_py, m)?)
}
