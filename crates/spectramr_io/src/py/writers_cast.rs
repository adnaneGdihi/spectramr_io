//! Python surface of the output cast (`sample/cast_output.rs`): the array is borrowed, the result
//! keeps numpy's `order="K"` layout (axes by decreasing absolute stride, as `astype` lays them out),
//! and the GIL is released while casting.

use super::super::core::names::named;
use super::super::sample::cast_output::{CastNan, cast_threads, target};
use super::alloc;
use super::core::cast_kernel::{Dst, Target};
use super::core::dtype::DType;
use super::core::half::F16;
use super::core::scoped_par;
use super::core::strided::View;
use super::plane::err;
use super::writers_files::borrow;
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// numpy's `order="K"` axis order: a stable sort by decreasing absolute stride.
fn k_order(strides: &[isize]) -> Vec<usize> {
    let mut axes: Vec<usize> = (0..strides.len()).collect();
    axes.sort_by_key(|&k| std::cmp::Reverse(strides[k].unsigned_abs()));
    axes
}

/// A fresh array of `D` in `shape`, filled from `view` with the GIL released.
fn filled<'py, D: Dst + numpy::Element>(
    py: Python<'py>,
    view: &View,
    (src, big): (DType, bool),
    affine: Option<(f64, f64)>,
    threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr: Bound<'py, PyArrayDyn<D>> = alloc::empty::<D>(py, view.shape(), false)?;
    {
        let mut w = arr.readwrite();
        let s = w.as_slice_mut()?;
        py.detach(|| cast_threads(view, src, big, s, affine, threads))
            .map_err(err)?;
    }
    Ok(arr.into_any())
}

/// `WriterService.cast(array, dtype)`; an integer dtype needs `nan`, the `writer.cast_nan` rule,
/// and a NaN bound then raises where the owner writes numpy's undefined 0 (owner ruling
/// 2026-12-05). With `scale` or `offset`, the cast of `array.astype(float64) * scale + offset`
/// (`OutputWriter`'s channel transform), fused.
#[pyfunction]
#[pyo3(signature = (array, dtype, *, scale=None, offset=None, nan=None))]
fn cast_output<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    dtype: &str,
    scale: Option<f64>,
    offset: Option<f64>,
    nan: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let t = target(dtype).map_err(err)?;
    // The one served rule value raises, which the cast below does; any other name is refused here.
    if let Some(s) = nan {
        named(&CastNan::NAMES, s).ok_or_else(|| {
            PyValueError::new_err(format!(
                "writer.cast_nan {s:?} is not served; served: {:?}",
                CastNan::NAMES.map(|(n, _)| n)
            ))
        })?;
    }
    let affine = (scale.is_some() || offset.is_some())
        .then(|| (scale.unwrap_or(1.0), offset.unwrap_or(0.0)));
    let np_dtype = py.import("numpy")?.getattr("dtype")?.call1((dtype,))?;
    if affine.is_none() && t.bounds().is_none() && array.getattr("dtype")?.eq(np_dtype)? {
        return Ok(array.clone()); // astype(copy=False): the same dtype hands the input back
    }
    let threads = scoped_par::threads().map_err(|e| err(e.into()))?;
    let b = borrow("array", array)?;
    let strides = array.getattr("strides")?.extract::<Vec<isize>>()?;
    let axes = k_order(&strides);
    let view = b.view.permuted(&axes).map_err(err)?;
    let (sb, a, n) = ((b.dtype, b.big), affine, threads);
    let out = match t {
        Target::F16 => filled::<F16>(py, &view, sb, a, n),
        Target::F32 => filled::<f32>(py, &view, sb, a, n),
        Target::F64 => filled::<f64>(py, &view, sb, a, n),
        Target::I16 => filled::<i16>(py, &view, sb, a, n),
        Target::U16 => filled::<u16>(py, &view, sb, a, n),
    }?;
    let mut back = vec![0usize; axes.len()];
    for (i, &a) in axes.iter().enumerate() {
        back[a] = i;
    }
    out.call_method1("transpose", (back,))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cast_output, m)?)
}
