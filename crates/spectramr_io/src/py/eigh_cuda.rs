//! CUDA binding of the batched Hermitian eigh (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and raw stream; `spectramr_io.hermitian` checks dtypes, shapes and devices and
//! owns the outputs. `gpu_init` must run first.

use super::plane::err;
use crate::backend::cuda::eigh_jacobi as cuda;
use pyo3::prelude::*;

/// Eigenvalues of the `batch` Hermitian `n x n` matrices at device pointer `a` (lower triangle)
/// into `w` ascending and the eigenvectors into the columns of `v`, enqueued on `stream`; `wide`
/// is complex128 / float64, else complex64 / float32. `n <= 32`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_eigh(
    py: Python<'_>,
    device: i32,
    stream: u64,
    a: u64,
    w: u64,
    v: u64,
    batch: usize,
    n: usize,
    wide: bool,
) -> PyResult<()> {
    py.detach(|| cuda::eigh(wide, (device, stream), a, w, v, batch, n))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_eigh, m)?)
}
