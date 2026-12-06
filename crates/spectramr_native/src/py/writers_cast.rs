//! Python surface of the output cast (`sample/cast_output.rs`): the array is borrowed, the result
//! keeps numpy's `order="K"` layout (axes by decreasing absolute stride, as `astype` lays them out),
//! and the GIL is released while casting.

use super::super::sample::cast_output::{Out, cast_threads};
use super::alloc;
use super::core::half::F16;
use super::core::scoped_par;
use super::plane::err;
use super::writers_files::borrow;
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `OutputDtype` (`config/schemas/data/outputs.py`), sorted as the owner lists it.
const DTYPES: [&str; 4] = ["float16", "float32", "int16", "uint16"];

/// numpy's `order="K"` axis order: a stable sort by decreasing absolute stride.
fn k_order(strides: &[isize]) -> Vec<usize> {
    let mut axes: Vec<usize> = (0..strides.len()).collect();
    axes.sort_by_key(|&k| std::cmp::Reverse(strides[k].unsigned_abs()));
    axes
}

fn filled<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: &[usize],
    fill: impl FnOnce(&mut [T]) -> super::core::error::Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let arr: Bound<'py, PyArrayDyn<T>> = alloc::empty::<T>(py, shape, false)?;
    {
        let mut w = arr.readwrite();
        let s = w.as_slice_mut()?;
        py.detach(|| fill(s)).map_err(err)?;
    }
    Ok(arr.into_any())
}

/// `WriterService.cast(array, dtype)`; a NaN bound for an integer dtype raises where the owner
/// writes numpy's undefined 0 (owner ruling 2026-12-05). With `scale` or `offset`, the
/// cast of `array.astype(float64) * scale + offset` (`OutputWriter`'s channel transform), fused.
#[pyfunction]
#[pyo3(signature = (array, dtype, *, scale=None, offset=None))]
fn cast_output<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    dtype: &str,
    scale: Option<f64>,
    offset: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    if !DTYPES.contains(&dtype) {
        // The owner's message (data/writers/service.py), the one refusal of an output dtype.
        let listed = DTYPES.map(|d| format!("'{d}'")).join(", ");
        return Err(PyValueError::new_err(format!(
            "output dtype '{dtype}' is not one of [{listed}]"
        )));
    }
    let affine = (scale.is_some() || offset.is_some())
        .then(|| (scale.unwrap_or(1.0), offset.unwrap_or(0.0)));
    let np_dtype = py.import("numpy")?.getattr("dtype")?.call1((dtype,))?;
    if affine.is_none() && dtype.starts_with("float") && array.getattr("dtype")?.eq(np_dtype)? {
        return Ok(array.clone()); // astype(copy=False): the same dtype hands the input back
    }
    let t = scoped_par::threads().map_err(|e| err(e.into()))?;
    let b = borrow("array", array)?;
    let strides = array.getattr("strides")?.extract::<Vec<isize>>()?;
    let axes = k_order(&strides);
    let view = b.view.permuted(&axes).map_err(err)?;
    let shape = view.shape().to_vec();
    let (src, big) = (b.dtype, b.big);
    let out = match dtype {
        "float16" => filled::<F16>(py, &shape, |d| {
            cast_threads(&view, src, big, Out::F16(d), affine, t)
        }),
        "float32" => filled::<f32>(py, &shape, |d| {
            cast_threads(&view, src, big, Out::F32(d), affine, t)
        }),
        "int16" => filled::<i16>(py, &shape, |d| {
            cast_threads(&view, src, big, Out::I16(d), affine, t)
        }),
        "uint16" => filled::<u16>(py, &shape, |d| {
            cast_threads(&view, src, big, Out::U16(d), affine, t)
        }),
        _ => unreachable!("checked against DTYPES above"),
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
