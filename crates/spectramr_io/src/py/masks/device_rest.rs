//! CUDA bindings of the rest of the mask draws (`--features cuda`, masks SSOT M8): Poisson-disc,
//! SLE budget and k-t masks drawn on the device at the host's (seed, index), bitwise. Arguments
//! are `data_ptr()` integers plus torch's ordinal and `cuda_stream`; `gpu_init` must run first
//! and nothing here synchronises. Scalars the host refuses on are refused here, before a launch.

use super::super::plane::err;
use crate::backend::cuda::masks::{kt, poisson, rep2d, sle};
use crate::masks::kt::{KT_ACS, KtMask};
use crate::masks::poisson::check_params;
use crate::masks::rules::acs_lines;
use crate::masks::sle as host_sle;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn bad(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

/// `u32` words of scratch one `h x w` Poisson mask needs (`gpu_poisson_masks`, `gpu_poisson_radius`).
#[pyfunction]
fn gpu_poisson_scratch_words(hw: usize) -> usize {
    poisson::scratch_words(hw)
}

/// `batch` Poisson-disc masks (uint8 `batch * h * w` at `out`): mask `b` is `_draw_poisson` of
/// sample `first + b` of the stream `seed` over the uint8 `support` and `calib` grids, with the
/// caller's `radius`. `status` (int32 `batch`): 0, 1 calib outside support, 2 calib fills
/// `count`, 3 `count` over the supported bins; `topups` (uint32 `batch`) the bins added to a short
/// saturated set; `scratch` is `batch * gpu_poisson_scratch_words(h * w)` uint32 words.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_poisson_masks(
    py: Python<'_>,
    device: i32,
    stream: u64,
    support: u64,
    calib: u64,
    h: usize,
    w: usize,
    count: usize,
    radius: f64,
    slope: f64,
    seed: u64,
    first: u64,
    out: u64,
    scratch: u64,
    status: u64,
    topups: u64,
    batch: usize,
) -> PyResult<()> {
    check_params(radius, slope).map_err(bad)?;
    py.detach(|| {
        poisson::masks(
            &rep2d::launch(device, stream)?,
            (support, calib),
            (h, w),
            (count, radius, slope),
            (seed, first),
            (out, scratch, status, topups),
            batch,
        )
    })
    .map_err(err)
}

/// The bisected Poisson radius (float64 at `out`) of the bins of `support` outside `calib` for
/// `need` kept bins: `bisect_radius` on the device. `kept` is `h * w` bytes of scratch.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_poisson_radius(
    py: Python<'_>,
    device: i32,
    stream: u64,
    support: u64,
    calib: u64,
    h: usize,
    w: usize,
    need: usize,
    slope: f64,
    scratch: u64,
    kept: u64,
    out: u64,
) -> PyResult<()> {
    check_params(0.0, slope).map_err(bad)?;
    py.detach(|| {
        poisson::radius(
            &rep2d::launch(device, stream)?,
            (support, calib),
            (h, w),
            (need, slope),
            (scratch, kept, out),
        )
    })
    .map_err(err)
}

/// Bytes of scratch one SLE mask of an `h x w` grid needs.
#[pyfunction]
fn gpu_sle_scratch_bytes(h: usize, w: usize) -> usize {
    sle::scratch_bytes(2 * h.max(w))
}

/// `batch` SLE budget masks (uint8 `batch * h * w` at `out`): mask `b` is `sle_budget` of
/// `n_points[b]` bins (int64 at `n_points`) of `allowed` (uint8 `batch * h * w`, or 0 for all)
/// from the stream `seeds[b]` (uint64). `shots` and `status` (int32 `batch`): the shots used, and
/// 0, 1 `n_points` over the allowed bins, 2 the 4096-shot cap reached first.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_sle_budget(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seeds: u64,
    n_points: u64,
    allowed: u64,
    h: usize,
    w: usize,
    out: u64,
    scratch: u64,
    shots: u64,
    status: u64,
    batch: usize,
) -> PyResult<()> {
    let g = sle::Sle {
        grid: (h, w),
        steps: 2 * h.max(w),
        max_traces: host_sle::MAX_TRACES,
        kappa: host_sle::KAPPA,
    };
    py.detach(|| {
        sle::budget(
            &rep2d::launch(device, stream)?,
            (seeds, n_points, allowed),
            &g,
            (out, scratch, shots, status),
            batch,
        )
    })
    .map_err(err)
}

/// `frames` k-t Gaussian variable-density masks (float32 `frames * h * w` at `out`, 1.0 sampled)
/// from the uniforms `start + f * h * w + i` of the stream `seed`: `KtMask::mask` on the device.
/// Refused as the owner's `kt_variable_density_mask` is.
#[pyfunction]
#[pyo3(signature = (device, stream, seed, start, h, w, acceleration, center_fraction, sigma, frames, out, line=false))]
#[allow(clippy::too_many_arguments)]
fn gpu_kt_mask(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seed: u64,
    start: u64,
    h: usize,
    w: usize,
    acceleration: f64,
    center_fraction: f64,
    sigma: f64,
    frames: usize,
    out: u64,
    line: bool,
) -> PyResult<()> {
    let m = KtMask {
        grid: [h, w],
        acceleration,
        center_fraction,
        sigma,
    };
    let (budget, _) = m.plan().map_err(err)?;
    let (rows, cols) = (
        acs_lines(h, center_fraction, KT_ACS),
        acs_lines(w, center_fraction, KT_ACS),
    );
    let k = kt::Kt {
        rows: (rows.start, rows.end),
        cols: (cols.start, cols.end),
        two_s2: (2.0 * sigma.powf(2.0)) as f32,
        clamp: (1e-12f64 as f32, (1.0 - 1e-7f64) as f32),
        line,
    };
    py.detach(|| {
        kt::mask(
            &rep2d::launch(device, stream)?,
            (seed, start),
            (h, w),
            budget,
            &k,
            frames,
            out,
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_poisson_scratch_words, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_poisson_masks, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_poisson_radius, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sle_scratch_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sle_budget, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_kt_mask, m)?)
}
