//! CUDA degrade-stage bindings (`--features cuda`): `data_ptr()` integers plus torch's ordinal
//! and `cuda_stream`; `spectramr_io.gpu` checks devices, dtypes and contiguity and owns the
//! workspace tensor. `gpu_init` (or `nufft2d_cuda_init`) must run first.

use super::super::core::error::Error;
use super::super::degrade::{Call, Pool, Source};
use super::cuda_arg::{at_least, buf, record_of, typestr_of};
use super::degrade::opts_of;
use super::degrade_inputs::{input_shapes_of, inputs_of};
use super::plane::err;
use crate::backend::cuda::degrade::{self as cuda, Buffers, rigid};
use crate::backend::cuda::runtime::{cubin_cache, cublas, libs, params, staging};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn call<'a>(
    source: Source,
    axis: &'a str,
    shape: Vec<usize>,
    theta: f64,
    seed: Option<i128>,
    pool: Option<&str>,
    chain: &'a [&'a str],
) -> PyResult<Call<'a>> {
    let pool = match pool {
        None => None,
        Some(p) => Some(
            Pool::NAMES
                .iter()
                .find(|(n, _)| *n == p)
                .map(|(_, v)| *v)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("pool must be 'call' or 'sample', got {p:?}"))
                })?,
        ),
    };
    let shape: [usize; 4] = shape.as_slice().try_into().map_err(|_| {
        PyValueError::new_err(format!("x must be 4-D (B, C, H, W), got shape {shape:?}"))
    })?;
    Ok(Call {
        source,
        name: axis,
        shape,
        theta,
        master_seed: seed,
        threads: 1,
        pool,
        chain,
    })
}

fn real_of(dtype: &str) -> PyResult<bool> {
    match dtype {
        "complex64" => Ok(false),
        "float32" => Ok(true),
        d => Err(PyValueError::new_err(format!(
            "the CUDA stage takes complex64 or float32, got {d}"
        ))),
    }
}

/// Open cuFFT and NVRTC from these absolute paths (torch's own copies) before any other call.
#[pyfunction]
fn gpu_init(cufft_path: std::path::PathBuf, nvrtc_path: std::path::PathBuf) -> PyResult<()> {
    libs::init(&cufft_path, &nvrtc_path)
        .map(|_| ())
        .map_err(err)
}

/// Open cuBLAS from this absolute path (torch's own copy); returns its version
/// (`major * 10000 + minor * 100 + patch`). The rotation path of `rigid_motion` needs it.
#[pyfunction]
fn gpu_init_cublas(path: std::path::PathBuf) -> PyResult<i32> {
    cublas::init(&path).map(|c| c.version).map_err(err)
}

/// What the device stage opened and how it routes: library paths and versions, the cuBLAS pins,
/// and the `rigid_motion` column-DFT route of `shape` when one is given.
#[pyfunction]
#[pyo3(signature = (shape=None))]
fn gpu_provenance(shape: Option<[usize; 4]>) -> PyResult<Vec<(&'static str, String)>> {
    let mut p = Vec::new();
    if let Ok(l) = libs::get() {
        p.push((
            "cufft",
            format!("{} ({})", l.cufft_path.display(), l.cufft_version),
        ));
        p.push(("nvrtc", l.nvrtc_path.display().to_string()));
    }
    match cublas::get() {
        Ok(c) => p.push(("cublas", format!("{} ({})", c.path.display(), c.version))),
        Err(_) => p.push(("cublas", "not opened".into())),
    }
    p.push(("cublas_math", "pedantic, atomics not allowed".into()));
    p.push(("kernel_params", params::source().into()));
    p.push(("cublas_work_bytes", cublas::WORK_BYTES.to_string()));
    p.push((
        "rigid_route_rule",
        format!(
            "cuBLAS CGEMM at H >= {}, else fused ({})",
            rigid::GEMM_MIN_H,
            rigid::ROUTE_EVIDENCE
        ),
    ));
    if let Some(s) = shape {
        p.push(("rigid_route", rigid::route(s).name().into()));
    }
    p.push(crate::transforms::device::plan_cache::provenance().map_err(err)?);
    p.push(crate::backend::cuda::runtime::plan::provenance().map_err(err)?);
    p.push(cubin_cache::provenance().map_err(err)?);
    Ok(p)
}

/// Keep compiled kernel modules in this absolute directory, or stop with `None`.
#[pyfunction]
#[pyo3(signature = (dir))]
fn gpu_set_kernel_cache(dir: Option<std::path::PathBuf>) -> PyResult<()> {
    cubin_cache::set_dir(dir.as_deref()).map_err(err)
}

/// Install `alloc(nbytes) -> tensor`, a pinned host uint8 tensor (torch's caching host
/// allocator), as the staging memory every device call's host tables are copied from.
#[pyfunction]
fn gpu_set_pinned_allocator(alloc: Py<PyAny>) {
    staging::set_pinned_allocator(move |n| {
        Python::attach(|py| -> PyResult<staging::Pinned> {
            let t = alloc.call1(py, (n,))?;
            let ptr: u64 = t.call_method0(py, "data_ptr")?.extract(py)?;
            Ok((ptr, Box::new(t)))
        })
        .map_err(|e| Error::Value(format!("pinned staging allocator: {e}")))
    });
}

/// The `(source, axis)` names the device stage runs.
#[pyfunction]
fn gpu_degrade_ops() -> Vec<(&'static str, &'static str)> {
    cuda::names()
}

/// Workspace bytes of `(source, axis)` on a `shape` batch of `dtype` on `device`; an op whose
/// region depends on the call reads `theta`, `options` and the shapes of `inputs` (never their
/// values).
#[pyfunction]
#[pyo3(signature = (source, axis, shape, dtype, device, theta=0.0, master_seed=None, options=None, pool=None, chain=None, inputs=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade_workspace(
    source: &str,
    axis: &str,
    shape: Vec<usize>,
    dtype: &str,
    device: i32,
    theta: f64,
    master_seed: Option<i128>,
    options: Option<&Bound<'_, PyDict>>,
    pool: Option<&str>,
    chain: Option<Vec<String>>,
    inputs: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    let chain = chain.unwrap_or_default();
    let chain: Vec<&str> = chain.iter().map(String::as_str).collect();
    let c = call(
        Source::parse(source).map_err(err)?,
        axis,
        shape,
        theta,
        master_seed,
        pool,
        &chain,
    )?;
    let real = real_of(dtype)?;
    let opts = opts_of(options)?;
    let shapes = input_shapes_of(inputs)?;
    let ws = cuda::WsCtx {
        ordinal: device,
        inputs: &shapes,
    };
    cuda::workspace(&c, real, &ws, &opts)
        .map(|l| l.bytes)
        .map_err(err)
}

/// `(source, axis)` at `theta` on the CUDA tensor `x` into the tensor `out` (same shape and dtype,
/// not overlapping), seeded as `degrade_into` seeds it, enqueued on `stream`. Every tensor is
/// checked here (device, dtype, contiguity, and the bytes the call needs) before anything runs.
#[pyfunction]
#[pyo3(signature = (source, axis, device, stream, x, out, shape, dtype, theta, master_seed, workspace, options=None, inputs=None, pool=None, chain=None, status=None, record=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade(
    py: Python<'_>,
    source: &str,
    axis: &str,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    dtype: &str,
    theta: f64,
    master_seed: Option<i128>,
    workspace: &Bound<'_, PyAny>,
    options: Option<&Bound<'_, PyDict>>,
    inputs: Option<&Bound<'_, PyDict>>,
    pool: Option<&str>,
    chain: Option<Vec<String>>,
    status: Option<&Bound<'_, PyAny>>,
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let chain = chain.unwrap_or_default();
    let chain: Vec<&str> = chain.iter().map(String::as_str).collect();
    let real = real_of(dtype)?;
    let ty = typestr_of(dtype)?;
    let ty = Some(ty.as_str());
    let need = shape.iter().product::<usize>() * if real { 4 } else { 8 };
    let xb = at_least(buf(x, "x", device, ty)?, need, "x")?;
    let ob = at_least(buf(out, "out", device, ty)?, need, "out")?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    let b = *shape.first().unwrap_or(&0);
    let st = match status {
        Some(t) => at_least(buf(t, "status", device, Some("<i4"))?, 4 * b, "status")?,
        None => 0,
    };
    let c = call(
        Source::parse(source).map_err(err)?,
        axis,
        shape,
        theta,
        master_seed,
        pool,
        &chain,
    )?;
    let opts = opts_of(options)?;
    let inputs = inputs_of(inputs)?;
    let record = record_of(record, device)?;
    let bufs = Buffers {
        x: xb,
        out: ob,
        workspace: (ws.ptr, ws.bytes),
        status: st,
        record,
    };
    py.detach(|| cuda::apply(&c, real, (device, stream), bufs, &opts, &inputs))
        .map_err(err)
}

/// `n` float32 normals (else uniforms) of the stream `seed` from draw `start` into the device
/// buffer `out`: the device generator, which a test compares with the host stream.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_draws(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seed: u64,
    start: u64,
    n: usize,
    normal: bool,
    out: u64,
) -> PyResult<()> {
    py.detach(|| cuda::draws(device, stream, seed, start, n, normal, out))
        .map_err(err)
}

/// The status codes `(source, axis)` writes, with their reasons (empty: it reports none).
#[pyfunction]
fn gpu_degrade_reasons(source: &str, axis: &str) -> PyResult<Vec<(i32, String)>> {
    let s = Source::parse(source).map_err(err)?;
    Ok(cuda::reasons(s, axis)
        .iter()
        .map(|(c, r)| (*c, (*r).to_string()))
        .collect())
}

/// The stream key of `(source, axis)`'s call under `master_seed`.
#[pyfunction]
fn gpu_stream_seed(source: &str, axis: &str, master_seed: i128) -> PyResult<u64> {
    cuda::stream_seed(Source::parse(source).map_err(err)?, axis, master_seed).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_init, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_init_cublas, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_provenance, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_set_pinned_allocator, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_set_kernel_cache, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_ops, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_draws, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stream_seed, m)?)
}
