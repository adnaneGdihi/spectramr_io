//! Python bindings of `kernels/norm` (see there for the equivalence). Real arrays are float32 or
//! float64; complex64 is read through numpy's zero-copy `view(float32)` as interleaved pairs.
//! Every `*_into` writes the caller's `out` (same dtype, not overlapping) with the GIL released and
//! returns the statistics it used, for provenance.

#[cfg(feature = "parity")]
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::{Unary, magnitude_threads, unary_threads};
use super::super::kernels::norm::stats;
#[cfg(feature = "parity")]
use super::super::kernels::norm::{self, map};
#[cfg(feature = "parity")]
use super::plane::{dispatch, no_overlap, threads_of, with_io};
use super::plane::{dtype_name, err};
use numpy::{Complex32, PyReadonlyArrayDyn};
use pyo3::prelude::*;

pub type Pairs = Option<(usize, usize)>;

/// `(x, out, complex)`: complex64 arrays as their float32 views.
#[cfg(feature = "parity")]
fn real_views<'py>(
    x: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, bool)> {
    if dtype_name("x", x)? == "complex64" {
        let v = |a: &Bound<'py, PyAny>| a.call_method1("view", ("float32",));
        return Ok((v(x)?, v(out)?, true));
    }
    Ok((x.clone(), out.clone(), false))
}

/// `compute_magnitude`: `|z|` (complex64), `sqrt(re^2 + im^2 + eps)` of `(pre, 2, post)` pairs, or `|x|`.
pub fn magnitude(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    pairs: Pairs,
    eps: f64,
    t: usize,
) -> PyResult<Vec<f32>> {
    if dtype_name("x", x)? == "complex64" {
        let a: PyReadonlyArrayDyn<'_, Complex32> = x.extract()?;
        let s = super::c_slice("x", &a)?;
        let mut m = vec![0f32; s.len()];
        py.detach(|| magnitude_threads(s, &mut m, t)).map_err(err)?;
        return Ok(m);
    }
    let a: PyReadonlyArrayDyn<'_, f32> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    py.detach(|| match pairs {
        Some((pre, post)) => {
            let mut m = vec![0f32; pre * post];
            stats::stacked_magnitude(s, pre, post, eps, &mut m, t).map(|_| m)
        }
        None => {
            let mut m = vec![0f32; s.len()];
            unary_threads(Unary::Abs, s, &mut m, t).map(|_| m)
        }
    })
    .map_err(err)
}

/// `normalize_zscore` (`eps`) or `ZNormalization` (no `eps`; `None` and `out` untouched at std 0).
#[pyfunction]
#[pyo3(signature = (x, out, eps=None, mask=None, threads=None))]
#[cfg(feature = "parity")]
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
#[cfg(feature = "parity")]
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

/// `normalize_percentile` on float32 or complex64; returns the scale.
#[pyfunction]
#[pyo3(signature = (x, out, percentile=0.99, eps=1e-8, out_range=(0.0, 1.0), clamp=true, min_scale=0.0, pairs=None, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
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
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let mag = magnitude(py, x, pairs, eps, t)?;
    let scale = py
        .detach(|| norm::quantile_scale(&mag, percentile, eps.max(min_scale), t))
        .map_err(err)?;
    let (xv, ov, complex) = real_views(x, out)?;
    with_io!(f32, xv, ov, |s, d, _shape| {
        py.detach(|| norm::divide(s, scale, complex, out_range, clamp, true, d, t))
            .map_err(err)?;
        Ok(scale)
    })
}

/// `normalize_kspace_robust`: divide by `scale` (else the clamped quantile of the magnitude of
/// `pairs`), then the log compression of `log_pairs` pairs when `log_scaling`. Returns the scale.
#[pyfunction]
#[pyo3(signature = (x, out, percentile=0.99, log_scaling=false, scale=None, pairs=None, log_pairs=None, eps=1e-8, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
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
    with_io!(f32, xv, ov, |s, d, _shape| {
        py.detach(|| norm::robust(s, scale, complex, log, eps, d, t))
            .map_err(err)?;
        Ok(scale)
    })
}

/// `denormalize_kspace_robust`: the log decompression (`expm1` of the magnitude clamped at
/// `ceiling`) when `log_scaling`, then `* scale`.
#[pyfunction]
#[pyo3(signature = (x, out, scale, log_scaling=false, pairs=None, eps=1e-8, ceiling=30.0, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
fn kspace_denormalize_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    scale: f32,
    log_scaling: bool,
    pairs: Pairs,
    eps: f64,
    ceiling: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let (xv, ov, complex) = real_views(x, out)?;
    let (pre, post) = if complex {
        (0, 0)
    } else {
        pairs.unwrap_or((0, 0))
    };
    with_io!(f32, xv, ov, |s, d, _shape| {
        py.detach(|| {
            if log_scaling {
                map::log_rescale(s, d, pre, post, eps, Some(ceiling), t)?;
                map::apply_inplace(d, &[norm::Step::Mul(f64::from(scale))], t)
            } else {
                map::apply(s, d, &[norm::Step::Mul(f64::from(scale))], t)
            }
        })
        .map_err(err)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(zscore_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(minmax_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(percentile_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(kspace_normalize_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(kspace_denormalize_into, m)?)?;
    super::norm_scale::register(m)
}
