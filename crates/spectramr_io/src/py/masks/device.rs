//! Python bindings of the device masks (`backend/cuda/masks/`): the families, the cascade's
//! nesting and the acquired-line budget on CUDA tensors, plus the host plan of a scheduled
//! family that the device reads (`masks_device_plan`, `parity`). Tensors are checked against
//! the call's device, dtype and extent (`cuda_arg`); nothing here synchronises. A datum the host
//! raises on lands in the call's `status` and folds into `record` (`gpu_status.reserve`).

#[cfg(feature = "cuda")]
use crate::backend::cuda::masks::{budget, family, timestep}; // budget: scratch sizes
#[cfg(feature = "cuda")]
use crate::backend::cuda::{runtime::rt::Launch, status};
#[cfg(feature = "cuda")]
use crate::py::cuda_arg::{at_least, buf, exact, record_of};
#[cfg(feature = "cuda")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The device description of a scheduled family: `(kind, rows, [core, center, pf], fraction[t],
/// center[t], table, pattern (ph, pw, bits))`, all resolved by the host owner.
#[cfg(feature = "parity")]
type Plan<'py> = (
    u32,
    bool,
    [f64; 3],
    Bound<'py, numpy::PyArray1<f64>>,
    Bound<'py, numpy::PyArray1<f64>>,
    Bound<'py, numpy::PyArray1<f64>>,
    Option<(usize, usize, Bound<'py, numpy::PyArray1<u8>>)>,
);

#[cfg(feature = "parity")]
#[pyfunction]
fn masks_device_plan<'py>(
    py: Python<'py>,
    family_name: &str,
    params: Bound<'py, pyo3::types::PyDict>,
    sched: Bound<'py, pyo3::types::PyDict>,
    h: usize,
    w: usize,
) -> PyResult<Plan<'py>> {
    use numpy::IntoPyArray;
    let s = super::timestep::scheduled(family_name, &params, &sched)?;
    let d = s.device_family(h, w).map_err(crate::py::plane::err)?;
    let pattern = d
        .pattern
        .as_ref()
        .map(|p| (p.shape[0], p.shape[1], p.bits.clone().into_pyarray(py)));
    Ok((
        d.kind,
        d.rows,
        d.scalars,
        d.fraction.into_pyarray(py),
        d.center.into_pyarray(py),
        d.table.into_pyarray(py),
        pattern,
    ))
}

#[cfg(feature = "cuda")]
fn err(e: crate::core::error::Error) -> PyErr {
    crate::py::plane::err(e)
}

/// The tensor `t` as `(pointer)`, `need` bytes of dtype `ty` on `device`.
#[cfg(feature = "cuda")]
fn ptr(t: &Bound<'_, PyAny>, what: &str, device: i32, ty: &str, need: usize) -> PyResult<u64> {
    at_least(buf(t, what, device, Some(ty))?, need, what)
}

#[cfg(feature = "cuda")]
fn fold(
    (device, stream): (i32, u64),
    (status, aux): (u64, u64),
    n: usize,
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let record = record_of(record, device)?;
    status::fold((device, stream), (status, aux), n, record).map_err(err)
}

/// Scratch bytes of the op `op` (`family`, `rank`, `take`, `dynamic`, `nest`) over `(h, w, batch)`;
/// `nest` is the uint32 counts of `batch` steps.
#[cfg(feature = "cuda")]
#[pyfunction]
fn gpu_masks_scratch(op: &str, h: usize, w: usize, batch: usize) -> PyResult<usize> {
    Ok(match op {
        "family" => family::scratch_bytes(h, w, batch),
        "rank" => budget::rank_scratch(h * w),
        "take" => budget::take_scratch(h, batch),
        "dynamic" => budget::dynamic_scratch(h, batch),
        "nest" => timestep::counts_bytes(batch),
        _ => return Err(PyValueError::new_err(format!("no scratch op {op:?}"))),
    })
}

/// `batch` masks of a scheduled family into `out` (uint8 `(batch, h, w)`): item `b` is the
/// mask at `steps[b]` for draw `indices[b]` of the stream `seed`. `tab` is `fraction` then
/// `center` (float64), `table` the plan's weights, `pattern` a learned pattern's bits.
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gpu_masks_family(
    py: Python<'_>,
    device_stream_g: (i32, u64),
    kind_rows_h_w_g: (u32, bool, usize, usize),
    batch_nsteps_seed_g: (usize, usize, u64),
    scalars: [f64; 3],
    steps_indices_tab_g: (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>),
    table_pattern_g: (
        Option<Bound<'_, PyAny>>,
        Option<(usize, usize, Bound<'_, PyAny>)>,
    ),
    out_status_aux_scratch_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let (device, stream) = device_stream_g;
    let (kind, rows, h, w) = kind_rows_h_w_g;
    let (batch, nsteps, seed) = batch_nsteps_seed_g;
    let (steps, indices, tab) = steps_indices_tab_g;
    let (table, pattern) = table_pattern_g;
    let (out, status, aux, scratch) = out_status_aux_scratch_g;
    let total = h * w;
    let b = scratch_buf(&scratch, device, family::scratch_bytes(h, w, batch))?;
    let bufs = family::Buffers {
        seed,
        steps: ptr(&steps, "steps", device, "<i8", 8 * batch)?,
        indices: ptr(&indices, "indices", device, "<i8", 8 * batch)?,
        tab: ptr(&tab, "tab", device, "<f8", 16 * nsteps)?,
        table: match &table {
            Some(t) => ptr(t, "table", device, "<f8", 0)?,
            None => 0,
        },
        pattern: match &pattern {
            Some((ph, pw, t)) => (*ph, *pw, ptr(t, "pattern", device, "|u1", ph * pw)?),
            None => (0, 0, 0),
        },
        out: ptr(&out, "out", device, "|u1", batch * total)?,
        status: ptr(&status, "status", device, "<i4", 4 * batch)?,
        aux: ptr(&aux, "aux", device, "<f8", 16 * batch)?,
        scratch: b,
    };
    let call = family::Call {
        kind,
        rows,
        h,
        w,
        batch,
        nsteps,
        scalars,
    };
    let need = family::scratch_bytes(h, w, batch);
    py.detach(|| {
        family::run(
            &Launch::new(&family::MODULE, device, stream)?,
            &call,
            &bufs,
            need,
        )
    })
    .map_err(err)?;
    fold((device, stream), (bufs.status, bufs.aux), batch, record)
}

#[cfg(feature = "cuda")]
fn scratch_buf(t: &Bound<'_, PyAny>, device: i32, need: usize) -> PyResult<u64> {
    ptr(t, "scratch", device, "|u1", need)
}

/// `enforce_nested` over `m` (uint8 `(steps, plane)`) in place; `counts` is uint32 `2 steps`.
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gpu_masks_nest(
    py: Python<'_>,
    device_stream_g: (i32, u64),
    steps_plane_g: (usize, usize),
    tol: f64,
    m_counts_status_aux_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let (device, stream) = device_stream_g;
    let (steps, plane) = steps_plane_g;
    let (m, counts, status, aux) = m_counts_status_aux_g;
    let (mp, cp) = (
        ptr(&m, "m", device, "|u1", steps * plane)?,
        exact(
            buf(&counts, "counts", device, Some("<u4"))?,
            timestep::counts_bytes(steps),
            "counts",
        )?,
    );
    let (sp, ap) = (
        ptr(&status, "status", device, "<i4", 4 * steps)?,
        ptr(&aux, "aux", device, "<f8", 16 * steps)?,
    );
    py.detach(|| {
        let l = Launch::new(&family::MODULE, device, stream)?;
        timestep::nest(&l, mp, (steps, plane), tol, cp, (sp, ap))
    })
    .map_err(err)?;
    fold((device, stream), (sp, ap), steps, record)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(masks_device_plan, m)?)?;
    #[cfg(feature = "cuda")]
    {
        m.add_function(wrap_pyfunction!(gpu_masks_scratch, m)?)?;
        m.add_function(wrap_pyfunction!(gpu_masks_family, m)?)?;
        m.add_function(wrap_pyfunction!(gpu_masks_nest, m)?)?;
        super::device_budget::register(m)?;
    }
    Ok(())
}
