//! CUDA binding of the batched Hermitian eigh (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and raw stream; `spectramr_io.hermitian` checks dtypes, shapes and devices and
//! owns the outputs. `gpu_init` must run first.

use super::plane::err;
use crate::backend::cuda::{eigh_jacobi as cuda, eigh_large as large};
use crate::core::error::Error;
use pyo3::prelude::*;

/// Eigenvalues of the `batch` Hermitian `n x n` matrices at device pointer `a` (lower triangle)
/// into `w` ascending and the eigenvectors into the columns of `v`, enqueued on `stream`; `wide`
/// is complex128 / float64, else complex64 / float32. `n > 32` takes complex64 and a `scratch` of
/// [`gpu_eigh_scratch_bytes`] bytes; `n <= 32` ignores `scratch`. `max_sweeps` is the tests' hook
/// for a matrix that does not converge (`n <= 32` only).
#[pyfunction]
#[pyo3(signature = (device, stream, a, w, v, batch, n, wide, scratch, max_sweeps=None))]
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
    scratch: u64,
    max_sweeps: Option<u32>,
) -> PyResult<()> {
    py.detach(|| match n {
        0..=cuda::MAX_N if max_sweeps.is_some() => {
            let (sweeps, at) = (max_sweeps.unwrap_or_default(), [a, w, v]);
            cuda::eigh_within(sweeps, wide, (device, stream), at, batch, n)
        }
        0..=cuda::MAX_N => cuda::eigh(wide, (device, stream), a, w, v, batch, n),
        _ if wide => Err(Error::Unsupported(format!(
            "the CUDA eigh takes complex128 for n <= {}, got {n}",
            cuda::MAX_N
        ))),
        _ => large::eigh((device, stream), [a, w, v, scratch], batch, n),
    })
    .map_err(err)
}

/// Bytes of workspace [`gpu_eigh`] needs for `batch` complex64 `n x n` matrices with `n > 32`.
#[pyfunction]
fn gpu_eigh_scratch_bytes(batch: usize, n: usize) -> usize {
    large::scratch_bytes(batch, n)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_eigh, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_eigh_scratch_bytes, m)?)
}
