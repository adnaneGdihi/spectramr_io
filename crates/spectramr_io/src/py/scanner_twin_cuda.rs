//! CUDA bindings of the scanner twin (`--features cuda`): every argument is a torch tensor checked
//! for device, contiguity, dtype and size. `spectramr_io.scanner_entries` owns the buffers;
//! `gpu_init` must run first.

use super::cuda_arg::{buf, typestr_of};
use super::plane::err;
use super::scanner_twin::PyPlan;
use crate::backend::cuda::scanner_twin::{self as cuda, Maps, Sums};
use crate::kernels::scanner_twin::Method;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The address of `t`, which must hold exactly `len` elements of `dtype`.
pub(super) fn ptr(
    t: &Bound<'_, PyAny>,
    what: &str,
    device: i32,
    dtype: &str,
    len: usize,
) -> PyResult<u64> {
    let b = buf(t, what, device, Some(&typestr_of(dtype)?))?;
    let size: usize = match dtype {
        "int32" | "float32" => 4,
        "complex128" => 16,
        _ => 8,
    };
    if b.bytes != len * size {
        return Err(PyValueError::new_err(format!(
            "{what} must hold {len} {dtype} values, got {} bytes",
            b.bytes
        )));
    }
    Ok(b.ptr)
}

/// `S` `(cells, lines)` and `status` int32 `[spread as float32 bits, error flags]`, zeroed. `tensor` is
/// the plan's `b_lines` and the `(6, cells)` diffusion tensors that stand for the ADC.
#[pyfunction]
#[pyo3(signature = (plan, device, stream, reps, lines, maps, s, status, tensor=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_scanner_signal(
    py: Python<'_>,
    plan: &Bound<'_, PyPlan>,
    device: i32,
    stream: u64,
    reps: &Bound<'_, PyAny>,
    lines: &Bound<'_, PyAny>,
    maps: Vec<Bound<'_, PyAny>>,
    s: &Bound<'_, PyAny>,
    status: &Bound<'_, PyAny>,
    tensor: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
) -> PyResult<()> {
    let p = &plan.get().p;
    let n = p.g.cells();
    let [t1, t2, pd, adc, ppm, b0, b1] =
        <[_; 7]>::try_from(maps).map_err(|_| PyValueError::new_err("seven maps are needed"))?;
    let m = |t: &Bound<'_, PyAny>, what: &str| ptr(t, what, device, "float32", n);
    let maps = Maps {
        t1: m(&t1, "t1_ms")?,
        t2: m(&t2, "t2_ms")?,
        pd: m(&pd, "pd")?,
        adc: m(&adc, "adc")?,
        ppm: m(&ppm, "ppm")?,
        b0: m(&b0, "b0_hz")?,
        b1: m(&b1, "b1_scale")?,
        tensor: match &tensor {
            None => (0, 0),
            Some((b, d)) => (
                ptr(b, "b_lines", device, "float64", 6 * p.b_lines.len())?,
                ptr(d, "the diffusion tensor", device, "float32", 6 * n)?,
            ),
        },
    };
    let reps = ptr(reps, "repetitions", device, "float64", 4 * p.reps.len())?;
    let lines = ptr(lines, "lines", device, "float64", 2 * p.lines.len())?;
    let s = ptr(s, "signal", device, "float32", n * p.lines.len())?;
    let status = ptr(status, "status", device, "int32", 2)?;
    py.detach(|| cuda::signal(p, (device, stream), (reps, lines), maps, s, status))
        .map_err(err)
}

/// k-space `(coil, line, nx)` into `out`; `scratch` is complex64 `(rows, coil, nx)`.
#[pyfunction]
#[pyo3(signature = (plan, device, stream, method, n_coils, s, t2, ppm, b0, coils, rows, scratch, out, spread=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_scanner_kspace(
    py: Python<'_>,
    plan: &Bound<'_, PyPlan>,
    device: i32,
    stream: u64,
    method: &str,
    n_coils: usize,
    s: &Bound<'_, PyAny>,
    t2: &Bound<'_, PyAny>,
    ppm: &Bound<'_, PyAny>,
    b0: &Bound<'_, PyAny>,
    coils: &Bound<'_, PyAny>,
    rows: &Bound<'_, PyAny>,
    scratch: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    spread: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let p = &plan.get().p;
    let method = Method::from_name(method).map_err(err)?;
    if method == Method::Auto {
        return Err(PyValueError::new_err(
            "resolve 'auto' before the k-space sum",
        ));
    }
    let (n, nl, nx) = (p.g.cells(), p.lines.len(), p.matrix.1);
    let b = Sums {
        s: ptr(s, "signal", device, "float32", n * nl)?,
        t2: ptr(t2, "t2_ms", device, "float32", n)?,
        ppm: ptr(ppm, "ppm", device, "float32", n)?,
        b0: ptr(b0, "b0_hz", device, "float32", n)?,
        coils: ptr(coils, "coil maps", device, "complex64", n_coils * n)?,
        rows: ptr(rows, "rows", device, "int64", nl)?,
        a: ptr(
            scratch,
            "scratch",
            device,
            "complex64",
            p.g.cells.0 * n_coils * nx,
        )?,
        out: ptr(out, "out", device, "complex64", n_coils * nl * nx)?,
        spread: spread
            .map(|t| ptr(t, "b0_spread_hz", device, "float32", 3 * n))
            .transpose()?
            .unwrap_or(0),
    };
    py.detach(|| cuda::kspace(p, (device, stream), method, n_coils, b))
        .map_err(err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_scanner_noise(
    py: Python<'_>,
    plan: &Bound<'_, PyPlan>,
    device: i32,
    stream: u64,
    seed: u64,
    n_coils: usize,
    rows: &Bound<'_, PyAny>,
    passes: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let p = &plan.get().p;
    let nl = p.lines.len();
    let rows = ptr(rows, "rows", device, "int64", nl)?;
    let passes = ptr(passes, "passes", device, "int64", nl)?;
    let out = ptr(out, "out", device, "complex64", n_coils * nl * p.matrix.1)?;
    py.detach(|| cuda::noise(p, (device, stream), seed, n_coils, (rows, passes), out))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_scanner_signal, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_scanner_kspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_scanner_noise, m)?)
}
