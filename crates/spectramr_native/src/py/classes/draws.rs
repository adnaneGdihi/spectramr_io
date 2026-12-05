//! The parameter draws and placements of the stock operations, over the crate's `rng::Stream`
//! and `kernels::math::crop_or_pad` (nothing reimplemented): the seed comes from the seed plan
//! (`spectramr.data.plane.draws`), draw `i` is a pure function of (seed, kind, i).

use super::super::super::kernels::math::crop_or_pad::{Plan, target_voxels};
use super::super::super::rng::Stream;
use super::super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Six = (usize, usize, usize, usize, usize, usize);

/// `n` uniforms in `[low, high)` (53 random bits) of the stream keyed by `seed`.
#[pyfunction]
#[pyo3(signature = (seed, n, low=0.0, high=1.0))]
fn plane_uniform(seed: u64, n: usize, low: f64, high: f64) -> PyResult<Vec<f64>> {
    let mut out = vec![0.0; n];
    Stream::from_seed(seed)
        .fill_uniform_f64(0, &mut out)
        .map_err(PyValueError::new_err)?;
    Ok(out.into_iter().map(|u| low + (high - low) * u).collect())
}

/// One index drawn with probability proportional to `weights` (`OneOf`).
#[pyfunction]
fn plane_choose(seed: u64, weights: Vec<f64>) -> PyResult<u64> {
    let mut out = [0u64; 1];
    Stream::from_seed(seed)
        .sample_weighted_into(0, &weights, &mut out)
        .map_err(PyValueError::new_err)?;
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
    let target = target_voxels(target, units, spacing, src).map_err(err)?;
    let mut plan = Plan::centred(src, target, only_crop, only_pad).map_err(err)?;
    if let (Some(seed), Some(c)) = (seed, plan.cropping) {
        let stream = Stream::from_seed(seed);
        let mut start = [0usize; 3];
        for (a, (b, e)) in c.iter().enumerate() {
            let mut s = [0u64; 1];
            stream
                .fill_below((b + e + 1) as u64, a as u64, &mut s)
                .map_err(PyValueError::new_err)?;
            start[a] = s[0] as usize;
        }
        plan = plan.with_crop_start(start).map_err(err)?;
    }
    let six = |v: Option<[(usize, usize); 3]>| {
        v.map(|p| (p[0].0, p[0].1, p[1].0, p[1].1, p[2].0, p[2].1))
    };
    Ok((six(plan.padding), six(plan.cropping)))
}

/// `n` integers uniform in `[0, bound)` of the stream keyed by `seed`.
#[pyfunction]
fn plane_below(seed: u64, bound: u64, n: usize) -> PyResult<Vec<u64>> {
    let mut out = vec![0; n];
    Stream::from_seed(seed)
        .fill_below(bound, 0, &mut out)
        .map_err(PyValueError::new_err)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(plane_choose, m)?)?;
    m.add_function(wrap_pyfunction!(plane_crop_or_pad_plan, m)?)?;
    m.add_function(wrap_pyfunction!(plane_below, m)?)
}
