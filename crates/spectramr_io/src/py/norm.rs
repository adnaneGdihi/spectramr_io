//! Python bindings of `kernels/norm` (see there for the equivalence). Real arrays are float32 or
//! float64; complex64 and complex128 are read through numpy's zero-copy `view(float32)` /
//! `view(float64)` as interleaved pairs. Every `*_into` writes the caller's `out` (same dtype,
//! C-contiguous, not overlapping) with the GIL released and returns the statistics it used, for
//! provenance.
//!
//! The quantile scale is float32 for every dtype: the owners take `torch.quantile` of
//! `magnitude.float()`, so a float64 magnitude is rounded to float32 first and the scale divides
//! the float64 data as its exact float64 value.

use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::{Unary, magnitude_threads, unary_threads};
use super::super::kernels::norm::{self, CStep, Step, map, stats};
use super::plane::{dispatch, dtype_name, err, no_overlap, same_dtype, threads_of, with_io};
use numpy::{Complex32, Complex64, Element, PyReadonlyArrayDyn};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

pub type Pairs = Option<(usize, usize)>;

/// `(x, out, complex)`: complex arrays as their real views.
fn real_views<'py>(
    x: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, bool)> {
    let real = match dtype_name("x", x)?.as_str() {
        "complex64" => "float32",
        "complex128" => "float64",
        _ => return Ok((x.clone(), out.clone(), false)),
    };
    let v = |a: &Bound<'py, PyAny>| a.call_method1("view", (real,));
    Ok((v(x)?, v(out)?, true))
}

/// The magnitude of real data: `sqrt(re^2 + im^2 + eps)` of `(pre, 2, post)` pairs, or `|x|`.
fn real_magnitude<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    pairs: Pairs,
    eps: f64,
    t: usize,
) -> PyResult<Vec<T>> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    py.detach(|| match pairs {
        Some((pre, post)) => {
            let mut m = vec![T::ZERO; pre * post];
            stats::stacked_magnitude(s, pre, post, eps, &mut m, t).map(|_| m)
        }
        None => {
            let mut m = vec![T::ZERO; s.len()];
            unary_threads(Unary::Abs, s, &mut m, t).map(|_| m)
        }
    })
    .map_err(err)
}

/// A float64 magnitude rounded to float32, as the owners' `magnitude.float()`.
fn narrow(m: Vec<f64>) -> Vec<f32> {
    m.into_iter().map(|v| v as f32).collect()
}

/// `compute_magnitude` in float32 (the quantile's precision): `|z|` (complex64, complex128),
/// `sqrt(re^2 + im^2 + eps)` of `(pre, 2, post)` pairs, or `|x|`; float64 data in float64, then
/// rounded once.
pub fn magnitude(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    pairs: Pairs,
    eps: f64,
    t: usize,
) -> PyResult<Vec<f32>> {
    match dtype_name("x", x)?.as_str() {
        "complex64" => {
            let a: PyReadonlyArrayDyn<'_, Complex32> = x.extract()?;
            let s = super::c_slice("x", &a)?;
            let mut m = vec![0f32; s.len()];
            py.detach(|| magnitude_threads(s, &mut m, t)).map_err(err)?;
            Ok(m)
        }
        "complex128" => {
            let a: PyReadonlyArrayDyn<'_, Complex64> = x.extract()?;
            let s = super::c_slice("x", &a)?;
            let mut m = vec![0f64; s.len()];
            py.detach(|| magnitude_threads(s, &mut m, t)).map_err(err)?;
            Ok(narrow(m))
        }
        "float64" => real_magnitude::<f64>(py, x, pairs, eps, t).map(narrow),
        "float32" => real_magnitude::<f32>(py, x, pairs, eps, t),
        other => Err(PyTypeError::new_err(format!(
            "the percentile and k-space normalizations take float32, float64, complex64 or \
             complex128, got {other}"
        ))),
    }
}

/// `normalize_zscore` (`eps`) or `ZNormalization` (no `eps`; `None` and `out` untouched at std 0).
#[pyfunction]
#[pyo3(signature = (x, out, eps=None, mask=None, threads=None))]
fn zscore_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    eps: Option<f64>,
    mask: Option<PyReadonlyArrayDyn<'_, u8>>,
    threads: Option<usize>,
) -> PyResult<Option<(f64, f64)>> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let m = mask
        .as_ref()
        .map(|m| super::c_slice("mask", m))
        .transpose()?;
    dispatch!(dtype_name("x", x)?, "zscore_into", |T| with_io!(T, x, out, |s, d, _shape| {
        let r = py.detach(|| norm::zscore(s, m, eps, d, t)).map_err(err)?;
        Ok(r.map(|(a, b)| (Real::to_f64(a), Real::to_f64(b))))
    }), [f32 => "float32", f64 => "float64"])
}

/// `normalize_minmax`; returns `(min, max, applied)`.
#[pyfunction]
#[pyo3(signature = (x, out, out_range=(0.0, 1.0), eps=1e-8, threads=None))]
fn minmax_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    out_range: (f64, f64),
    eps: f64,
    threads: Option<usize>,
) -> PyResult<(f64, f64, bool)> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    dispatch!(dtype_name("x", x)?, "minmax_into", |T| with_io!(T, x, out, |s, d, _shape| {
        let (a, b, done) = py.detach(|| norm::minmax(s, out_range, eps, d, t)).map_err(err)?;
        Ok((Real::to_f64(a), Real::to_f64(b), done))
    }), [f32 => "float32", f64 => "float64"])
}

/// `normalize_percentile` on float32, float64, complex64 or complex128; returns the float32
/// scale. On complex data `clamp` raises (as `torch.clamp` does) and a shifted `out_range` scales
/// both parts and shifts the real part only, as torch's complex arithmetic does.
#[pyfunction]
#[pyo3(signature = (x, out, percentile=0.99, eps=1e-8, out_range=(0.0, 1.0), clamp=true, min_scale=0.0, pairs=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn percentile_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    percentile: f64,
    eps: f64,
    out_range: (f64, f64),
    clamp: bool,
    min_scale: f64,
    pairs: Pairs,
    threads: Option<usize>,
) -> PyResult<f32> {
    same_dtype(py, x, out)?;
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let mag = magnitude(py, x, pairs, eps, t)?;
    let scale = py
        .detach(|| norm::quantile_scale(&mag, percentile, eps.max(min_scale), t))
        .map_err(err)?;
    let (xv, ov, complex) = real_views(x, out)?;
    dispatch!(dtype_name("x", &xv)?, "percentile_into", |T| with_io!(T, xv, ov, |s, d, _shape| {
        let k = T::from_f64(f64::from(scale));
        py.detach(|| norm::divide(s, k, complex, out_range, clamp, true, d, t)).map_err(err)?;
        Ok(scale)
    }), [f32 => "float32", f64 => "float64"])
}

/// `normalize_kspace_robust`: divide by `scale` (else the clamped quantile of the magnitude of
/// `pairs`), then the log compression of `log_pairs` pairs when `log_scaling`. Returns the scale,
/// float32 for every dtype (the owner reads a caller's scale as float32 too).
#[pyfunction]
#[pyo3(signature = (x, out, percentile=0.99, log_scaling=false, scale=None, pairs=None, log_pairs=None, eps=1e-8, threads=None))]
#[allow(clippy::too_many_arguments)]
fn kspace_normalize_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    percentile: f64,
    log_scaling: bool,
    scale: Option<f32>,
    pairs: Pairs,
    log_pairs: Pairs,
    eps: f64,
    threads: Option<usize>,
) -> PyResult<f32> {
    same_dtype(py, x, out)?;
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let scale = match scale {
        Some(s) => s,
        None => {
            let mag = magnitude(py, x, pairs, eps, t)?;
            py.detach(|| norm::quantile_scale(&mag, percentile, eps, t))
                .map_err(err)?
        }
    };
    let (xv, ov, complex) = real_views(x, out)?;
    let pre_post = if complex {
        (0, 0)
    } else {
        log_pairs.or(pairs).unwrap_or((0, 0))
    };
    let log = log_scaling.then_some(pre_post);
    dispatch!(dtype_name("x", &xv)?, "kspace_normalize_into", |T| with_io!(T, xv, ov, |s, d, _shape| {
        let k = T::from_f64(f64::from(scale));
        py.detach(|| norm::robust(s, k, complex, log, eps, d, t)).map_err(err)?;
        Ok(scale)
    }), [f32 => "float32", f64 => "float64"])
}

/// `denormalize_kspace_robust`: the log decompression (`expm1` of the magnitude clamped at
/// `ceiling`) when `log_scaling`, then `* scale` (rounded to float32 for float32 data, as a weak
/// Python scalar is; complex data by torch's complex multiply).
#[pyfunction]
#[pyo3(signature = (x, out, scale, log_scaling=false, pairs=None, eps=1e-8, ceiling=30.0, threads=None))]
#[allow(clippy::too_many_arguments)]
fn kspace_denormalize_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    scale: f64,
    log_scaling: bool,
    pairs: Pairs,
    eps: f64,
    ceiling: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    same_dtype(py, x, out)?;
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let (xv, ov, complex) = real_views(x, out)?;
    let (pre, post) = if complex {
        (0, 0)
    } else {
        pairs.unwrap_or((0, 0))
    };
    dispatch!(dtype_name("x", &xv)?, "kspace_denormalize_into", |T| with_io!(T, xv, ov, |s, d, _shape| {
        let k = T::from_f64(scale).to_f64();
        py.detach(|| {
            if log_scaling {
                map::log_rescale(s, d, pre, post, eps, Some(ceiling), t)?;
                return if complex {
                    map::apply_complex_inplace(d, &[CStep::Mul(k)], t)
                } else {
                    map::apply_inplace(d, &[Step::Mul(k)], t)
                };
            }
            if complex {
                map::apply_complex(s, d, &[CStep::Mul(k)], t)
            } else {
                map::apply(s, d, &[Step::Mul(k)], t)
            }
        })
        .map_err(err)
    }), [f32 => "float32", f64 => "float64"])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(zscore_into, m)?)?;
    m.add_function(wrap_pyfunction!(minmax_into, m)?)?;
    m.add_function(wrap_pyfunction!(percentile_into, m)?)?;
    m.add_function(wrap_pyfunction!(kspace_normalize_into, m)?)?;
    m.add_function(wrap_pyfunction!(kspace_denormalize_into, m)?)?;
    super::norm_scale::register(m)
}
