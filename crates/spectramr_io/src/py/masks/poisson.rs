//! Python bindings of the batched Poisson-disc masks (see `poisson.rs` for the contract).
//! Every array is C-contiguous bool; sample `b` of a call is drawn from `(seed, first_index + b)`.

use super::super::alloc::zeros;
use super::super::plane::no_overlap;
use crate::core::error::Error;
use crate::masks::poisson::{self, Geometry, MaskProblem};
#[cfg(feature = "parity")]
use numpy::PyArray2;
use numpy::{
    PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

type MasksAndTopups<'py> = (Bound<'py, PyArray3<bool>>, Bound<'py, PyArray1<u32>>);

fn err(msg: impl Into<String>) -> PyErr {
    super::super::plane::err(Error::Value(msg.into()))
}

fn grid<'a>(name: &str, a: &'a PyReadonlyArray2<'_, bool>) -> PyResult<(&'a [bool], usize, usize)> {
    let (h, w) = (a.shape()[0], a.shape()[1]);
    if h == 0 || w == 0 || h * w > u32::MAX as usize {
        return Err(err(format!(
            "{name} must be a non-empty (H, W) grid, got {h}x{w}"
        )));
    }
    let s = super::super::c_slice(name, a)?;
    Ok((s, h, w))
}

/// Checks `out` is `(B, h, w)` and that sample indices do not overflow; returns `B`.
fn batch_out<'a>(
    out: &'a mut PyReadwriteArray3<'_, bool>,
    h: usize,
    w: usize,
    first_index: u64,
) -> PyResult<(&'a mut [bool], usize)> {
    let shape = out.shape().to_vec();
    if shape[1..] != [h, w] {
        return Err(err(format!(
            "shape mismatch: grid {h}x{w} vs out {shape:?}"
        )));
    }
    if first_index.checked_add(shape[0] as u64).is_none() {
        return Err(err("first_index + batch overflows u64"));
    }
    let s = super::super::c_slice_mut("out", out)?;
    Ok((s, shape[0]))
}

/// Saturated variable-density Poisson-disc sets on `allowed`, written into `out` `(B, H, W)`.
#[pyfunction]
#[pyo3(signature = (allowed, radius, out, seed, first_index=0, density_slope=3.0))]
fn poisson_disc_into(
    py: Python<'_>,
    allowed: PyReadonlyArray2<'_, bool>,
    radius: f64,
    mut out: PyReadwriteArray3<'_, bool>,
    seed: u64,
    first_index: u64,
    density_slope: f64,
) -> PyResult<()> {
    no_overlap(py, allowed.as_any(), out.as_any())?;
    poisson::check_params(radius, density_slope).map_err(err)?;
    let (a, h, w) = grid("allowed", &allowed)?;
    let (dst, _) = batch_out(&mut out, h, w, first_index)?;
    py.detach(|| {
        let g = Geometry::new(a, h, w, radius, density_slope);
        poisson::saturate_batch_into(&g, seed, first_index, dst)
    })
    .map_err(err)
}

/// Allocating form of [`poisson_disc_into`]: returns `(batch, H, W)` bool.
#[pyfunction]
#[pyo3(signature = (allowed, radius, batch, seed, first_index=0, density_slope=3.0))]
fn poisson_disc<'py>(
    py: Python<'py>,
    allowed: PyReadonlyArray2<'py, bool>,
    radius: f64,
    batch: usize,
    seed: u64,
    first_index: u64,
    density_slope: f64,
) -> PyResult<Bound<'py, PyArray3<bool>>> {
    let shape = [batch, allowed.shape()[0], allowed.shape()[1]];
    let out = zeros::<bool>(py, &shape, false)?.cast_into::<PyArray3<bool>>()?;
    poisson_disc_into(
        py,
        allowed,
        radius,
        out.readwrite(),
        seed,
        first_index,
        density_slope,
    )?;
    Ok(out)
}

/// `_draw_poisson` per sample: `calib` plus a Poisson-disc set on `support & ~calib`, trimmed or
/// topped up to exactly `count` bins. Returns the per-sample top-up counts, `(B,)` uint32.
#[pyfunction]
#[pyo3(signature = (support, calib, count, radius, out, seed, first_index=0, density_slope=3.0))]
#[allow(clippy::too_many_arguments)]
fn poisson_masks_into<'py>(
    py: Python<'py>,
    support: PyReadonlyArray2<'py, bool>,
    calib: PyReadonlyArray2<'py, bool>,
    count: usize,
    radius: f64,
    mut out: PyReadwriteArray3<'py, bool>,
    seed: u64,
    first_index: u64,
    density_slope: f64,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    no_overlap(py, support.as_any(), out.as_any())?;
    no_overlap(py, calib.as_any(), out.as_any())?;
    let (s, h, w) = grid("support", &support)?;
    let (c, hc, wc) = grid("calib", &calib)?;
    if (hc, wc) != (h, w) {
        return Err(err(format!(
            "shape mismatch: support {h}x{w} vs calib {hc}x{wc}"
        )));
    }
    let (dst, batch) = batch_out(&mut out, h, w, first_index)?;
    let mut topups = vec![0u32; batch];
    py.detach(|| -> Result<(), String> {
        let p = MaskProblem::new(s, c, (h, w), count, radius, density_slope)?;
        poisson::draw_batch_into(&p, seed, first_index, dst, &mut topups)
    })
    .map_err(err)?;
    Ok(PyArray1::from_vec(py, topups))
}

/// Allocating form of [`poisson_masks_into`]: returns `(masks (batch, H, W) bool, topups)`.
#[pyfunction]
#[pyo3(signature = (support, calib, count, radius, batch, seed, first_index=0, density_slope=3.0))]
#[allow(clippy::too_many_arguments)]
fn poisson_masks<'py>(
    py: Python<'py>,
    support: PyReadonlyArray2<'py, bool>,
    calib: PyReadonlyArray2<'py, bool>,
    count: usize,
    radius: f64,
    batch: usize,
    seed: u64,
    first_index: u64,
    density_slope: f64,
) -> PyResult<MasksAndTopups<'py>> {
    let shape = [batch, support.shape()[0], support.shape()[1]];
    let out = zeros::<bool>(py, &shape, false)?.cast_into::<PyArray3<bool>>()?;
    let t = poisson_masks_into(
        py,
        support,
        calib,
        count,
        radius,
        out.readwrite(),
        seed,
        first_index,
        density_slope,
    )?;
    Ok((out, t))
}

/// Largest DC radius whose saturated set on `allowed` (fixed Philox stream) holds `need` bins.
#[pyfunction]
#[pyo3(signature = (allowed, need, density_slope=3.0))]
fn poisson_radius(
    py: Python<'_>,
    allowed: PyReadonlyArray2<'_, bool>,
    need: usize,
    density_slope: f64,
) -> PyResult<f64> {
    poisson::check_params(0.0, density_slope).map_err(err)?;
    let (a, h, w) = grid("allowed", &allowed)?;
    let n = a.iter().filter(|&&v| v).count();
    if need == 0 || need > n {
        return Err(err(format!(
            "need must be in [1, {n}] (the allowed bins), got {need}"
        )));
    }
    Ok(py.detach(|| poisson::bisect_radius(a, h, w, need, density_slope)))
}

/// The per-bin quarter-bin radius `q` as int32 `(H, W)`, for parity with the Python function.
#[pyfunction]
#[pyo3(signature = (height, width, radius, density_slope=3.0))]
#[cfg(feature = "parity")]
fn poisson_quantised_radius<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
    radius: f64,
    density_slope: f64,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    poisson::check_params(radius, density_slope).map_err(err)?;
    if height
        .checked_mul(width)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(err(format!(
            "height x width must fit the mask grid limit, got {height}x{width}"
        )));
    }
    let q = poisson::quantised_radius(height, width, radius, density_slope);
    PyArray1::from_vec(py, q).reshape([height, width])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(poisson_disc_into, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_disc, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_masks_into, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_masks, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_radius, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(poisson_quantised_radius, m)?)?;
    Ok(())
}
