//! CUDA bindings of the mask draws (`--features cuda`): `data_ptr()` integers plus torch's
//! ordinal and `cuda_stream`. `gpu_init` must run first; nothing here synchronises.

use super::super::plane::err;
use crate::backend::cuda::masks;
use pyo3::prelude::*;

/// `batch` permutations of `0..n` (uint32, `batch * n`) at `out`: chain `b` is permutation number
/// `indices[b]` of the stream `seeds[b]` (uint64 tensors at `seeds`, `indices`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_draw_perm(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seeds: u64,
    indices: u64,
    out: u64,
    n: usize,
    batch: usize,
) -> PyResult<()> {
    py.detach(|| {
        masks::perm(
            &masks::launch(device, stream)?,
            seeds,
            indices,
            out,
            n,
            batch,
        )
    })
    .map_err(err)
}

/// The `n` weighted keys (float64 at `out`) of sample `index` of the stream `seed` over the
/// float64 weights at `w`; `+inf` for a weight of zero.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_draw_keys(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seed: u64,
    index: u64,
    w: u64,
    out: u64,
    n: usize,
) -> PyResult<()> {
    py.detach(|| masks::keys(&masks::launch(device, stream)?, seed, index, w, out, n))
        .map_err(err)
}

/// `batch` draws below `n >= 1` (uint64 at `out`): draw `indices[b]` of the stream `seeds[b]`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_draw_below(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seeds: u64,
    indices: u64,
    n: u64,
    out: u64,
    batch: usize,
) -> PyResult<()> {
    py.detach(|| {
        masks::below(
            &masks::launch(device, stream)?,
            seeds,
            indices,
            n,
            out,
            batch,
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_draw_perm, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_draw_keys, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_draw_below, m)?)
}
