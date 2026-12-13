//! CUDA binding of the reorient gather (`--features cuda`): `data_ptr()` integers plus torch's
//! ordinal and `cuda_stream`; `spectramr_io.reorient` checks devices and owns the output tensor.
//! `gpu_init` must run first.

use super::core::reorient::Gather;
use super::plane::err;
use crate::backend::cuda::reorient as cuda;
use pyo3::prelude::*;

/// `dst` = the `(lead, *shape)` volumes at device pointer `src`, flipped and transposed as in
/// `reorient_cpu`, enqueued on `stream`; `elem` is the element width in bytes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_reorient(
    py: Python<'_>,
    device: i32,
    stream: u64,
    src: u64,
    dst: u64,
    elem: usize,
    lead: usize,
    shape: [usize; 3],
    perm: [usize; 3],
    flips: [bool; 3],
) -> PyResult<()> {
    let g = Gather::new(lead, shape, perm, flips).map_err(err)?;
    py.detach(|| cuda::reorient(&g, elem, (device, stream), src, dst))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_reorient, m)?)
}
