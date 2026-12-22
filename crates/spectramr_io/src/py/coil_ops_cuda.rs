//! CUDA bindings of the per-pixel coil ops (`--features cuda`): `data_ptr()` integers plus torch's
//! ordinal and raw stream; `spectramr_io.coil_ops` checks devices, dtypes, shapes and contiguity
//! and owns every tensor. `gpu_init` must run first. Nothing here synchronises.

use super::plane::err;
use crate::backend::cuda::coil_ops::{self as cuda, Kind};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// The coil data kind of torch's dtype name (`"torch.complex64"`).
fn kind(name: &str) -> PyResult<Kind> {
    let (wide, complex) = match name {
        "torch.float32" => (false, false),
        "torch.float64" => (true, false),
        "torch.complex64" => (false, true),
        "torch.complex128" => (true, true),
        other => {
            return Err(PyTypeError::new_err(format!(
                "coil data must be float32, float64, complex64 or complex128, got {other}"
            )));
        }
    };
    Ok(Kind { wide, complex })
}

/// `unit_coil_rss` of the `(pre, coils, post)` device maps at `maps` into `out`, dtype `dtype`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_unit_coil_rss(
    py: Python<'_>,
    device: i32,
    stream: u64,
    maps: u64,
    out: u64,
    dtype: &str,
    shape: (usize, usize, usize),
    eps: f64,
) -> PyResult<()> {
    let k = kind(dtype)?;
    py.detach(|| cuda::unit_rss((device, stream), (maps, out), k, shape, eps))
        .map_err(err)
}

/// `y = M x` along axis 1 of the `(pre, coils, post)` device data at `x` into `y`; `dtype` is the
/// data's (complex, or interleaved real), `m` complex of its precision, per slice when `per_slice`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_coil_mix(
    py: Python<'_>,
    device: i32,
    stream: u64,
    m: u64,
    x: u64,
    y: u64,
    dtype: &str,
    per_slice: bool,
    shape: (usize, usize, usize),
    k: usize,
) -> PyResult<()> {
    let kd = kind(dtype)?;
    py.detach(|| cuda::mix((device, stream), (m, x, y), kd, per_slice, shape, k))
        .map_err(err)
}

/// SENSE combine of the `(pre, coils, hw)` complex64 device images at `img` and maps at `maps` into
/// `(pre, hw)` at `out`: the plain adjoint, or with `floor = (floors, frac)` the ratio floored at
/// `frac` of each plane's peak, `floors` a `pre`-long float32 device workspace.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_sense_combine(
    py: Python<'_>,
    device: i32,
    stream: u64,
    img: u64,
    maps: u64,
    out: u64,
    shape: (usize, usize, usize),
    floor: Option<(u64, f64)>,
) -> PyResult<()> {
    py.detach(|| cuda::sense_combine((device, stream), (img, maps, out), shape, floor))
        .map_err(err)
}

/// The coil RSS of the `(pre, coils, post)` float32 (`complex` false) or complex64 device data at
/// `x` into float32 `out` `(pre, post)`.
#[pyfunction]
fn gpu_coil_rss(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: u64,
    out: u64,
    complex: bool,
    shape: (usize, usize, usize),
) -> PyResult<()> {
    py.detach(|| cuda::rss((device, stream), (x, out), complex, shape))
        .map_err(err)
}

/// `|x|` of `n` complex64 device elements into float32 `out`.
#[pyfunction]
fn gpu_coil_magnitude(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: u64,
    out: u64,
    n: usize,
) -> PyResult<()> {
    py.detach(|| cuda::magnitude((device, stream), (x, out), n))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_unit_coil_rss, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_coil_mix, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sense_combine, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_coil_rss, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_coil_magnitude, m)?)
}
