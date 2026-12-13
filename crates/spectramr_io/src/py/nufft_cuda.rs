//! CUDA NUFFT bindings: `data_ptr()` integers plus torch's ordinal and `cuda_stream`; the Python
//! backend checks dtypes and devices. `nufft2d_cuda_init` must run first.

use super::super::super::kernels::nufft::Geometry;
use super::super::plane::err;
use crate::backend::cuda::nufft::{self as cuda, dcf, fft, ops};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn geo(h: usize, w: usize) -> PyResult<Geometry> {
    Geometry::owner_default(h, w).map_err(err)
}

fn planned(geo: &Geometry, m: usize, plan: u64) -> PyResult<ops::Planned<'_>> {
    let lay = ops::Layout::new(geo, m).map_err(err)?;
    Ok(ops::Planned { geo, m, plan, lay })
}

/// Byte offsets of the device plan of `m` samples on an `(height, width)` image.
#[pyfunction]
fn nufft2d_cuda_plan_layout(
    py: Python<'_>,
    m: usize,
    height: usize,
    width: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let l = ops::Layout::new(&geo(height, width)?, m).map_err(err)?;
    let d = PyDict::new(py);
    for (k, v) in [
        ("base", l.base),
        ("w0", l.w0),
        ("w1", l.w1),
        ("apod0", l.apod0),
        ("apod1", l.apod1),
        ("start", l.start),
        ("order", l.order),
        ("flag", l.flag),
        ("bytes", l.bytes),
    ] {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Build the plan of the device trajectory `traj` (`(2, m)` float32) into the buffer `plan`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nufft2d_cuda_plan(
    py: Python<'_>,
    device: i32,
    stream: u64,
    traj: u64,
    m: usize,
    height: usize,
    width: usize,
    plan: u64,
) -> PyResult<()> {
    let g = geo(height, width)?;
    py.detach(|| {
        let l = cuda::launch(device, stream)?;
        ops::build_plan(&l, &g, traj, m, plan).map(|_| ())
    })
    .map_err(err)
}

/// One stage, `pad` (images to grids), `interp` (grids to samples), `spread` (samples to grids,
/// `sorted` or atomic, times `weights` when non-zero) or `crop` (grids to images).
#[pyfunction]
#[pyo3(signature = (stage, device, stream, plan, m, height, width, src, dst, items, weights=0, sorted=true))]
#[allow(clippy::too_many_arguments)]
fn nufft2d_cuda_stage(
    py: Python<'_>,
    stage: &str,
    device: i32,
    stream: u64,
    plan: u64,
    m: usize,
    height: usize,
    width: usize,
    src: u64,
    dst: u64,
    items: usize,
    weights: u64,
    sorted: bool,
) -> PyResult<()> {
    let g = geo(height, width)?;
    let p = planned(&g, m, plan)?;
    if !matches!(stage, "pad" | "interp" | "spread" | "crop") {
        return Err(PyValueError::new_err(format!(
            "unknown NUFFT CUDA stage {stage:?}"
        )));
    }
    py.detach(|| {
        let l = cuda::launch(device, stream)?;
        match stage {
            "pad" => p.pad(&l, src, dst, items),
            "interp" => p.interp(&l, src, dst, items),
            "spread" => p.spread(&l, src, weights, dst, items, sorted),
            _ => p.crop(&l, src, dst, items),
        }
    })
    .map_err(err)
}

/// cuFFT work-area bytes `nufft2d_cuda_apply` needs for `items` grids of `(height, width)`.
#[pyfunction]
fn nufft2d_cuda_work_bytes(
    device: i32,
    height: usize,
    width: usize,
    items: usize,
) -> PyResult<usize> {
    let g = geo(height, width)?;
    let l = cuda::launch(device, 0).map_err(err)?;
    fft::work_bytes(&l, device, g.grid, items).map_err(err)
}

/// The whole forward (`adjoint=False`, images to samples) or adjoint on the stream with cuFFT;
/// `grid` is a caller workspace of `items * 4 * height * width` complex64 and `work` one of at
/// least `nufft2d_cuda_work_bytes` bytes (cuFFT's work area: the plan allocates nothing). Without
/// `work`, one is allocated through torch on the caller's stream and held per (device, stream,
/// grid, items).
#[pyfunction]
#[pyo3(signature = (adjoint, device, stream, plan, m, height, width, src, dst, grid, items, weights=0, sorted=true, work=0, work_bytes=0))]
#[allow(clippy::too_many_arguments)]
fn nufft2d_cuda_apply(
    py: Python<'_>,
    adjoint: bool,
    device: i32,
    stream: u64,
    plan: u64,
    m: usize,
    height: usize,
    width: usize,
    src: u64,
    dst: u64,
    grid: u64,
    items: usize,
    weights: u64,
    sorted: bool,
    work: u64,
    work_bytes: usize,
) -> PyResult<()> {
    let g = geo(height, width)?;
    let p = planned(&g, m, plan)?;
    let wk = if work == 0 {
        let need = cuda::launch(device, stream)
            .and_then(|l| fft::work_bytes(&l, device, g.grid, items))
            .map_err(err)?;
        let key = (device, stream, [g.grid.0, g.grid.1, 0], items);
        super::super::cuda_work::torch_work(py, key, need)?
    } else {
        (work, work_bytes)
    };
    py.detach(|| {
        let l = cuda::launch(device, stream)?;
        if adjoint {
            p.spread(&l, src, weights, grid, items, sorted)?;
            fft::fft_grids(&l, device, grid, g.grid, items, wk, true)?;
            p.crop(&l, grid, dst, items)
        } else {
            p.pad(&l, src, grid, items)?;
            fft::fft_grids(&l, device, grid, g.grid, items, wk, false)?;
            p.interp(&l, grid, dst, items)
        }
    })
    .map_err(err)
}

/// Device bytes `nufft2d_cuda_prefix_dcf` needs as `scratch` for `m` samples and `prefixes` rungs.
#[pyfunction]
fn nufft2d_cuda_dcf_scratch_bytes(
    height: usize,
    width: usize,
    m: usize,
    prefixes: usize,
) -> PyResult<usize> {
    Ok(dcf::scratch_bytes(&geo(height, width)?, m, prefixes))
}

/// Pipe-Menon density compensation of each prefix `lengths[t]` of the device trajectory `traj`
/// (`(2, m)` float32) into `out` `(len(lengths), m)` float32, `normalise` as the CPU's
/// `nufft2d_prefix_dcf`. `plan` is a buffer of the plan layout's `bytes`, `scratch` of
/// `nufft2d_cuda_dcf_scratch_bytes`. Waits once, for the plan's out-of-range check, then only
/// enqueues. Every sum has a fixed order (the sorted scatter), so repeated calls are bitwise
/// equal; against the CPU kernel it differs by float32 rounding.
#[pyfunction]
#[pyo3(signature = (device, stream, traj, m, height, width, lengths, iterations, plan, scratch, out, normalise=true))]
#[allow(clippy::too_many_arguments)]
fn nufft2d_cuda_prefix_dcf(
    py: Python<'_>,
    device: i32,
    stream: u64,
    traj: u64,
    m: usize,
    height: usize,
    width: usize,
    lengths: Vec<usize>,
    iterations: usize,
    plan: u64,
    scratch: u64,
    out: u64,
    normalise: bool,
) -> PyResult<()> {
    let g = geo(height, width)?;
    let job = dcf::Job {
        traj,
        m,
        lens: &lengths,
        iterations,
        normalise,
        plan,
        scratch,
        out,
    };
    py.detach(|| dcf::prefix_dcf(device, stream, &g, &job))
        .map_err(err)
}

/// [`nufft_trajectory`](super::traj)'s `(traj, dcf)` written to the device buffers `traj_dst`
/// (`(2, N)` float32) and `dcf_dst` (`(N,)`), `N` from `nufft_trajectory_len`. The coordinates
/// are built on the host in the owner's operation order (an O(N) setup cost, bitwise the CPU
/// path's) and uploaded on the stream.
#[pyfunction]
#[pyo3(signature = (device, stream, kind, height, width, traj_dst, dcf_dst, params=None))]
#[allow(clippy::too_many_arguments)]
fn nufft_cuda_trajectory(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kind: &str,
    height: usize,
    width: usize,
    traj_dst: u64,
    dcf_dst: u64,
    params: Option<Bound<'_, PyDict>>,
) -> PyResult<()> {
    let spec = super::traj::Spec::parse(kind, height, width, params.as_ref())?;
    let (t, d) = py.detach(|| spec.build())?;
    let n = t.kx.len() as u64;
    py.detach(|| {
        let l = cuda::launch(device, stream)?;
        l.upload(traj_dst, &t.kx)?;
        l.upload(traj_dst + 4 * n, &t.ky)?;
        l.upload(dcf_dst, &d)
    })
    .map_err(err)
}

/// Open cuFFT and NVRTC from these absolute paths (torch's own copies) before any other call.
#[pyfunction]
fn nufft2d_cuda_init(
    cufft_path: std::path::PathBuf,
    nvrtc_path: std::path::PathBuf,
) -> PyResult<()> {
    cuda::libs::init(&cufft_path, &nvrtc_path)
        .map(|_| ())
        .map_err(err)
}

/// `(cufft_path, nvrtc_path, cufft_version, (nvrtc_major, nvrtc_minor))`, or None before init.
#[pyfunction]
fn nufft2d_cuda_libraries() -> Option<(String, String, i32, (i32, i32))> {
    cuda::libs::get().ok().map(|l| {
        (
            l.cufft_path.display().to_string(),
            l.nvrtc_path.display().to_string(),
            l.cufft_version,
            l.nvrtc_version,
        )
    })
}

/// `(current context, device primary context, (major, minor))` as integers.
#[pyfunction]
fn nufft2d_cuda_contexts(device: i32) -> PyResult<(u64, u64, (i32, i32))> {
    let (cur, primary) = cuda::contexts(device).map_err(err)?;
    let arch = cuda::launch(device, 0).map_err(err)?.arch();
    Ok((cur, primary, arch))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nufft2d_cuda_init, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_libraries, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_plan_layout, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_plan, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_stage, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_apply, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_work_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_dcf_scratch_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_prefix_dcf, m)?)?;
    m.add_function(wrap_pyfunction!(nufft_cuda_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_cuda_contexts, m)?)
}
