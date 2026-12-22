//! CUDA binding of `resample:interpolate` (bilinear, bicubic, nearest) and `resample:grid_sample`
//! (`--features cuda`): `spectramr_io.resample_ops` passes torch's ordinal and raw stream, owns
//! the output tensor and checks devices; every tensor's device, dtype, contiguity and bytes are
//! checked here again. `gpu_init` must run first. Nothing here synchronises.

use super::cuda_arg::{buf, exact, typestr_of};
use super::plane::err;
use crate::backend::cuda::interp::{self as cuda, Mode};
use crate::core::dtype::DType;
use crate::kernels::interp::grid_sample::Padding;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `F.interpolate(x, size, mode, align_corners)` of the device tensor `x` `shape` `(B, C, H, W)`
/// into `out` `(B, C, Ho, Wo)`, enqueued on `stream`. `dtype` is the numpy name of both tensors'
/// element (`nearest` takes any; the caller views a dtype without a typestr as an integer).
#[pyfunction]
#[pyo3(signature = (device, stream, x, out, shape, size, mode, dtype, align_corners=false))]
#[allow(clippy::too_many_arguments)]
fn gpu_interpolate(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: [usize; 4],
    size: [usize; 2],
    mode: &str,
    dtype: &str,
    align_corners: bool,
) -> PyResult<()> {
    let mode = Mode::parse(mode).map_err(err)?;
    let d = DType::from_name(dtype)
        .ok_or_else(|| PyValueError::new_err(format!("unknown dtype {dtype:?}")))?;
    cuda::check_dtype(mode, d).map_err(err)?;
    let ty = typestr_of(dtype)?;
    let ty = Some(ty.as_str());
    let [b, c, h, w] = shape;
    let planes = b * c;
    let xp = exact(buf(x, "x", device, ty)?, planes * h * w * d.size(), "x")?;
    let op = exact(
        buf(out, "out", device, ty)?,
        planes * size[0] * size[1] * d.size(),
        "out",
    )?;
    py.detach(|| {
        cuda::interpolate(
            (device, stream),
            (xp, op),
            mode,
            d,
            planes,
            [h, w],
            size,
            align_corners,
        )
    })
    .map_err(err)
}

/// `F.grid_sample(x, grid, "bilinear", padding_mode, align_corners)` of float32 device tensors:
/// `x` `shape` `(N, C, H, W)` with `grid` `(N, Ho, Wo, 2)`, or `(N, C, D, H, W)` with
/// `(N, Do, Ho, Wo, 3)`; `out_size` is the grid's spatial shape.
#[pyfunction]
#[pyo3(signature = (device, stream, x, grid, out, shape, out_size, padding_mode="zeros", align_corners=false))]
#[allow(clippy::too_many_arguments)]
fn gpu_grid_sample(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    grid: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    out_size: Vec<usize>,
    padding_mode: &str,
    align_corners: bool,
) -> PyResult<()> {
    let pad = Padding::parse(padding_mode).map_err(err)?;
    let k = shape.len().saturating_sub(2);
    if !(k == 2 || k == 3) || out_size.len() != k {
        return Err(PyValueError::new_err(format!(
            "gpu_grid_sample wants x (N, C, (D,) H, W) and a grid of the same rank; got shape \
             {shape:?}, out_size {out_size:?}"
        )));
    }
    let f4 = Some("<f4");
    let points = out_size.iter().product::<usize>();
    let (n, c) = (shape[0], shape[1]);
    let xp = exact(
        buf(x, "x", device, f4)?,
        shape.iter().product::<usize>() * 4,
        "x",
    )?;
    let gp = exact(buf(grid, "grid", device, f4)?, n * points * k * 4, "grid")?;
    let op = exact(buf(out, "out", device, f4)?, n * c * points * 4, "out")?;
    py.detach(|| {
        cuda::grid_sample(
            (device, stream),
            (xp, gp, op),
            &shape,
            points,
            pad,
            align_corners,
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_grid_sample, m)?)
}
