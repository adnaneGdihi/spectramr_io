//! Python bindings of the device budget (`backend/cuda/masks/budget.rs`): ranking, counts, the
//! lines each sample keeps and the dynamic lines, on CUDA tensors. Self-contained, as
//! `masks_device.rs`: nothing synchronises, and what the host raises on lands in `status`.

use crate::backend::cuda::masks::budget;
use crate::backend::cuda::{runtime::rt::Launch, status};
use crate::py::cuda_arg::{at_least, buf, record_of};
use pyo3::prelude::*;

fn err(e: crate::core::error::Error) -> PyErr {
    crate::py::plane::err(e)
}

fn ptr(t: &Bound<'_, PyAny>, what: &str, device: i32, ty: &str, need: usize) -> PyResult<u64> {
    at_least(buf(t, what, device, Some(ty))?, need, what)
}

fn scratch_buf(t: &Bound<'_, PyAny>, device: i32, need: usize) -> PyResult<u64> {
    ptr(t, "scratch", device, "|u1", need)
}

fn fold(
    (device, stream): (i32, u64),
    (status, aux): (u64, u64),
    n: usize,
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let record = record_of(record, device)?;
    status::fold((device, stream), (status, aux), n, record).map_err(err)
}

/// `rank_lines` (`bins` false, `h` lines) or `rank_bins` of the uint8 cascade `(t, n)`.
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gpu_masks_budget_rank(
    py: Python<'_>,
    device_stream_g: (i32, u64),
    t_h_w_bins_g: (usize, usize, usize, bool),
    cascade_core_in_g: (Bound<'_, PyAny>, Option<Bound<'_, PyAny>>),
    order_kept_core_scratch_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
) -> PyResult<()> {
    let (device, stream) = device_stream_g;
    let (t, h, w, bins) = t_h_w_bins_g;
    let (cascade, core_in) = cascade_core_in_g;
    let (order, kept, core, scratch) = order_kept_core_scratch_g;
    let n = if bins { h * w } else { h };
    let c = ptr(&cascade, "cascade", device, "|u1", t * n)?;
    let ci = match &core_in {
        Some(x) => ptr(x, "core_in", device, "|u1", n)?,
        None => 0,
    };
    let o = (
        ptr(&order, "order", device, "<i8", 8 * n)?,
        ptr(&kept, "kept", device, "<i8", 8 * t)?,
        ptr(&core, "core", device, "|u1", n)?,
    );
    let s = scratch_buf(&scratch, device, budget::rank_scratch(n))?;
    py.detach(|| {
        let l = Launch::new(&budget::MODULE, device, stream)?;
        budget::rank(&l, (c, ci), (t, h, w, bins), o, s)
    })
    .map_err(err)
}

/// `acquired_budget` and the lines of `budget_lines`: `table` int64 `(b, t)` from `kept` and
/// the rows of `acquired`, then each sample's kept lines at `steps[s]` into `out`.
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gpu_masks_budget_take(
    py: Python<'_>,
    device_stream_g: (i32, u64),
    n_t_b_g: (usize, usize, usize),
    strict: bool,
    order_kept_steps_acquired_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
    table_nacq_out_status_aux_scratch_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let (device, stream) = device_stream_g;
    let (n, t, b) = n_t_b_g;
    let (order, kept, steps, acquired) = order_kept_steps_acquired_g;
    let (table, nacq, out, status, aux, scratch) = table_nacq_out_status_aux_scratch_g;
    let (order_p, kept_p, steps_p, acq_p) = (
        ptr(&order, "order", device, "<i8", 8 * n)?,
        ptr(&kept, "kept", device, "<i8", 8 * t)?,
        ptr(&steps, "steps", device, "<i8", 8 * b)?,
        ptr(&acquired, "acquired", device, "|u1", b * n)?,
    );
    let (table_p, nacq_p, out_p, status_p, aux_p) = (
        ptr(&table, "table", device, "<i8", 8 * b * t)?,
        ptr(&nacq, "nacq", device, "<i8", 8 * b)?,
        ptr(&out, "out", device, "|u1", b * n)?,
        ptr(&status, "status", device, "<i4", 4 * b)?,
        ptr(&aux, "aux", device, "<f8", 16 * b)?,
    );
    let s = scratch_buf(&scratch, device, budget::take_scratch(n, b))?;
    py.detach(|| {
        let l = Launch::new(&budget::MODULE, device, stream)?;
        budget::acquired(&l, acq_p, (n, b), nacq_p)?;
        budget::counts(&l, (kept_p, nacq_p), (n, t, b), strict, table_p)?;
        let ptrs = (order_p, table_p, steps_p, acq_p);
        budget::take(&l, ptrs, (n, t, b), (out_p, status_p, aux_p), s)
    })
    .map_err(err)?;
    fold((device, stream), (status_p, aux_p), b, record)
}

/// `acquired_budget`: `table` int64 `(b, t)` from `kept` and `nacq` (int64 counts per sample).
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::type_complexity)]
fn gpu_masks_budget_counts(
    py: Python<'_>,
    ds: (i32, u64),
    nt: (usize, usize, usize),
    strict: bool,
    tensors: (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>),
) -> PyResult<()> {
    let ((device, stream), (n, t, b), (kept, nacq, table)) = (ds, nt, tensors);
    let p = (
        ptr(&kept, "kept", device, "<i8", 8 * t)?,
        ptr(&nacq, "nacq", device, "<i8", 8 * b)?,
    );
    let tp = ptr(&table, "table", device, "<i8", 8 * b * t)?;
    py.detach(|| {
        let l = Launch::new(&budget::MODULE, device, stream)?;
        budget::counts(&l, p, (n, t, b), strict, tp)
    })
    .map_err(err)
}

/// `dynamic_lines` of `b` samples of `n` lines into `out` (uint8 `(b, n)`).
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gpu_masks_budget_dynamic(
    py: Python<'_>,
    device_stream_g: (i32, u64),
    n_b_g: (usize, usize),
    draws_acquired_core_shuffle_budget_t_g: (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ),
    out_scratch_g: (Bound<'_, PyAny>, Bound<'_, PyAny>),
) -> PyResult<()> {
    let (device, stream) = device_stream_g;
    let (n, b) = n_b_g;
    let (draws, acquired, core, shuffle, budget_t) = draws_acquired_core_shuffle_budget_t_g;
    let (out, scratch) = out_scratch_g;
    let p = (
        ptr(&draws, "draws", device, "|u1", b * n)?,
        ptr(&acquired, "acquired", device, "|u1", b * n)?,
        ptr(&core, "core", device, "|u1", n)?,
        ptr(&shuffle, "shuffle", device, "<i8", 8 * b * n)?,
        ptr(&budget_t, "budget", device, "<i8", 8 * b)?,
    );
    let o = ptr(&out, "out", device, "|u1", b * n)?;
    let s = scratch_buf(&scratch, device, budget::dynamic_scratch(n, b))?;
    py.detach(|| {
        let l = Launch::new(&budget::MODULE, device, stream)?;
        budget::dynamic(&l, p, (n, b), o, s)
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_masks_budget_rank, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_masks_budget_take, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_masks_budget_counts, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_masks_budget_dynamic, m)?)
}
