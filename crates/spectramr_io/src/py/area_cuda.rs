//! CUDA binding of the area interpolation (`--features cuda`): `data_ptr()` integers plus torch's
//! ordinal and `cuda_stream`; `spectramr_io.resample_ops` checks devices and dtypes and owns the
//! output tensor. `gpu_init` must run first. Nothing here synchronises.

use super::plane::err;
use crate::backend::cuda::area as cuda;
use crate::core::dtype::DType;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// The `planes` volumes `[z, y, x]` at device pointer `x` averaged into `out` `[zo, yo, xo]`;
/// `dtype` is torch's name (`"torch.float32"`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_area(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: u64,
    out: u64,
    dtype: &str,
    planes: usize,
    size: [usize; 3],
    out_size: [usize; 3],
) -> PyResult<()> {
    let dt = DType::from_torch_name(dtype)
        .ok_or_else(|| PyTypeError::new_err(format!("{dtype} is not a dtype area knows")))?;
    py.detach(|| cuda::area((device, stream), (x, out), dt, planes, size, out_size))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_area, m)?)
}
