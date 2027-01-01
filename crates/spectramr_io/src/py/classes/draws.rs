//! The parameter draws and placements of the stock operations, over the crate's `rng::Stream`
//! and `kernels::math::crop_or_pad` (nothing reimplemented): the seed comes from the seed plan
//! (`spectramr_io.subjects.draws`), draw `i` is a pure function of (seed, kind, i).

use super::super::super::kernels::math::crop_or_pad::{Plan, bounding_box, target_voxels};
use super::super::super::rng::Stream;
use super::super::super::transforms::stage::crop_pad::placement;
use super::super::super::transforms::stage::warp::coarse_points;
use super::super::plane::{Six, err, six};
use super::tensor::{readable, view};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `n` uniforms in `[low, high)` (53 random bits) of the stream keyed by `seed`.
#[pyfunction]
#[pyo3(signature = (seed, n, low=0.0, high=1.0))]
fn plane_uniform(seed: u64, n: usize, low: f64, high: f64) -> PyResult<Vec<f64>> {
    let mut out = vec![0.0; n];
    Stream::from_owner_seed(seed)
        .fill_uniform_f64(0, &mut out)
        .map_err(err)?;
    Ok(out.into_iter().map(|u| low + (high - low) * u).collect())
}

/// One index drawn with probability proportional to `weights` (`OneOf`).
#[pyfunction]
fn plane_choose(seed: u64, weights: Vec<f64>) -> PyResult<u64> {
    let mut out = [0u64; 1];
    Stream::from_owner_seed(seed)
        .sample_weighted_into(0, &weights, &mut out)
        .map_err(err)?;
    Ok(out[0])
}

/// `CropOrPad`'s `(padding, cropping)` for a target in `units` (None keeps an axis): centred, or
/// with crop starts drawn uniformly from the stream keyed by `seed` (`location="random"`).
#[pyfunction]
#[pyo3(signature = (src, target, units, spacing, only_crop, only_pad, seed=None))]
fn plane_crop_or_pad_plan(
    src: [usize; 3],
    target: [Option<f64>; 3],
    units: &str,
    spacing: [f64; 3],
    only_crop: bool,
    only_pad: bool,
    seed: Option<u64>,
) -> PyResult<(Option<Six>, Option<Six>)> {
    let stream = seed.map(Stream::from_owner_seed);
    let plan = placement(
        src,
        target,
        units,
        spacing,
        only_crop,
        only_pad,
        stream.as_ref(),
    )
    .map_err(err)?;
    Ok((six(plan.padding), six(plan.cropping)))
}

/// `CropOrPad(mask_name=...)`'s `(padding, cropping)`: `target` (in `units`; the mask's bounding
/// box when None) centred on the box of the non-zero voxels of the mask's first channel. None when
/// the mask is empty, for the caller's centred fallback.
#[pyfunction]
#[pyo3(signature = (mask, target, units, spacing))]
fn plane_mask_crop_or_pad_plan(
    mask: &Bound<'_, PyAny>,
    target: Option<[Option<f64>; 3]>,
    units: &str,
    spacing: [f64; 3],
) -> PyResult<Option<(Option<Six>, Option<Six>)>> {
    let mask = readable(mask, "mask")?;
    let v = view(&mask)?;
    if v.itemsize != 1 || v.shape.len() != 4 || v.shape[0] == 0 {
        return Err(PyValueError::new_err(format!(
            "the mask must be a (C, X, Y, Z) bool tensor, got shape {:?} of {}-byte elements",
            v.shape, v.itemsize
        )));
    }
    let src = [v.shape[1], v.shape[2], v.shape[3]];
    let target = target
        .map(|t| target_voxels(t, units, spacing, src))
        .transpose()
        .map_err(err)?;
    // SAFETY: `mask` is held for the whole call; the first channel is its first X*Y*Z bytes.
    let first = unsafe { &v.bytes()[..src.iter().product::<usize>()] };
    let Some((lo, hi)) = bounding_box(first, src).map_err(err)? else {
        return Ok(None);
    };
    let plan = Plan::around_box(src, lo, hi, target);
    Ok(Some((six(plan.padding), six(plan.cropping))))
}

/// `n` integers uniform in `[0, bound)` of the stream keyed by `seed`.
#[pyfunction]
fn plane_below(seed: u64, bound: u64, n: usize) -> PyResult<Vec<u64>> {
    let mut out = vec![0; n];
    Stream::from_owner_seed(seed)
        .fill_below(bound, 0, &mut out)
        .map_err(err)?;
    Ok(out)
}

/// `RandomElasticDeformation.get_params`'s float32 coarse field `(nx, ny, nz, 3)` from the stream
/// keyed by `seed` (the stage's own draw).
#[pyfunction]
fn plane_coarse_field<'py>(
    py: Python<'py>,
    seed: u64,
    shape: [usize; 3],
    max_displacement: [f64; 3],
    locked: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let u = coarse_points(
        &Stream::from_owner_seed(seed),
        shape,
        max_displacement,
        locked,
    )
    .map_err(err)?;
    PyArray1::from_vec(py, u).reshape(vec![shape[0], shape[1], shape[2], 3])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_coarse_field, m)?)?;
    m.add_function(wrap_pyfunction!(plane_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(plane_choose, m)?)?;
    m.add_function(wrap_pyfunction!(plane_crop_or_pad_plan, m)?)?;
    m.add_function(wrap_pyfunction!(plane_mask_crop_or_pad_plan, m)?)?;
    m.add_function(wrap_pyfunction!(plane_below, m)?)
}
