//! `gpu_stage_run`, the one Python-to-Rust crossing of `spectramr_io.gpu_stage.stage`: the
//! batch's CUDA tensors in, planned once, the outputs, status cells and workspace allocated
//! through torch's caching allocator, the stage enqueued on the caller's stream, the outputs out.
//! Tensors are read through `shape`, `dtype` and `data_ptr()`; the launch still holds every
//! address to its allocation (`subject::check`). Nothing here waits for the device.

use super::super::backend::cuda::status::RECORD_BYTES;
use super::super::backend::cuda::subject::{self as cuda, Buffers, Extents};
use super::super::transforms::device::{self, Call};
use super::classes::meta_py::{As, meta_out};
use super::plane::err;
use super::subject_cuda::{descs, entries, split};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyString, PyTuple};

static TORCH: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
static RESERVE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// What one stage call hands back to `gpu_stage.stage`: the keys it read, the output tensors
/// (plan order), the status cells (None without a status), the host entries, the dropped keys,
/// the `like` rows, the host stage's warnings, and the status call id (0 without a status).
type Run<'py> = (
    Vec<String>,
    Vec<(String, Bound<'py, PyAny>)>,
    Option<Bound<'py, PyAny>>,
    Vec<(String, Vec<Bound<'py, PyAny>>)>,
    Vec<String>,
    Vec<(String, String, String)>,
    Vec<String>,
    i32,
);

fn empty<'py>(
    py: Python<'py>,
    shape: &[usize],
    dtype: &str,
    device: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, u64)> {
    let torch = TORCH
        .get_or_try_init(py, || py.import("torch").map(Bound::unbind))?
        .bind(py);
    let kw = PyDict::new(py);
    kw.set_item("dtype", torch.getattr(dtype)?)?;
    kw.set_item("device", device)?;
    let t = torch
        .getattr("empty")?
        .call(PyTuple::new(py, shape)?, Some(&kw))?;
    let ptr = t.call_method0("data_ptr")?.extract()?;
    Ok((t, ptr))
}

/// The address of `gpu_status.reserve`'s record tensor (int32, on `ordinal`, at least
/// [`RECORD_BYTES`]), read through `data_ptr()` like the batch tensors.
fn record_ptr(t: &Bound<'_, PyAny>, ordinal: i32) -> PyResult<u64> {
    let dev: i32 = t.call_method0("get_device")?.extract()?;
    let n: usize = t.call_method0("numel")?.extract()?;
    let dtype = t.getattr("dtype")?.str()?.to_string();
    if dev != ordinal || dtype != "torch.int32" || 4 * n < RECORD_BYTES {
        return Err(PyValueError::new_err(format!(
            "record: a {dtype} tensor of {n} values on device {dev}; the call needs int32 x \
             {} on device {ordinal}",
            RECORD_BYTES / 4
        )));
    }
    t.call_method0("data_ptr")?.extract()
}

/// `t` itself when it is a CUDA tensor; a host one (an image dict's affine) copied to `device`
/// from pinned memory on torch's current stream, without waiting.
fn on_device<'py>(
    t: &Bound<'py, PyAny>,
    device: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if t.getattr("is_cuda")?.extract()? {
        return Ok(t.clone());
    }
    let kw = PyDict::new(t.py());
    kw.set_item("non_blocking", true)?;
    t.call_method0("pin_memory")?
        .call_method("to", (device,), Some(&kw))
}

/// Stage `name` on the batch tensors `tensors` (`(key, tensor)`, all on `device`, a
/// `torch.device`) with each item's options `items` and meta `meta`, enqueued on `stream`.
/// `ids` name the items in a status message; the status record is reserved only when the plan
/// writes a status.
#[pyfunction]
#[pyo3(signature = (name, tensors, items, meta, ids, device, stream, image="input", seeds=None, piece=false))]
#[allow(clippy::too_many_arguments)]
fn gpu_stage_run<'py>(
    py: Python<'py>,
    name: &str,
    tensors: Vec<(String, Bound<'py, PyAny>)>,
    items: Vec<Bound<'py, PyDict>>,
    meta: Vec<Bound<'py, PyDict>>,
    ids: Bound<'py, PyTuple>,
    device: Bound<'py, PyAny>,
    stream: u64,
    image: &str,
    seeds: Option<Vec<u64>>,
    piece: bool,
) -> PyResult<Run<'py>> {
    let ordinal: i32 = device.getattr("index")?.extract()?;
    let mut shaped = Vec::with_capacity(tensors.len());
    for (k, t) in &tensors {
        let shape: Vec<usize> = t.getattr("shape")?.extract()?;
        let dtype = t.getattr("dtype")?.str()?.to_string();
        let dtype = dtype.strip_prefix("torch.").unwrap_or(&dtype).to_owned();
        shaped.push((k.clone(), shape, dtype));
    }
    let (inputs, (parsed, res), metas) = (descs(shaped)?, split(name, &items)?, entries(&meta)?);
    let call = Call {
        name,
        inputs: &inputs,
        items: &parsed,
        meta: &metas,
        seeds: seeds.as_deref(),
        image,
        res: &res,
        prepared: Default::default(),
    };
    let (p, need) = if piece {
        piece_plan(&call, ordinal)
    } else {
        cuda::plan(&call, ordinal)
    }
    .map_err(err)?;
    // `held` keeps the uploads alive until the launch is queued.
    let (mut in_ptrs, mut ext_in, mut held) = (Vec::new(), Vec::new(), Vec::new());
    for key in &p.reads {
        let at = tensors.iter().position(|(k, _)| k == key).ok_or_else(|| {
            PyValueError::new_err(format!("{name}: the plan reads {key:?}, not in the batch"))
        })?;
        let t = on_device(&tensors[at].1, &device)?;
        if !t.call_method0("is_contiguous")?.extract::<bool>()? {
            let k = PyString::new(py, key).repr()?;
            return Err(PyValueError::new_err(format!(
                "{name}: batch[{k}] must be contiguous (tensor.contiguous())"
            )));
        }
        let d = &inputs[at].1;
        in_ptrs.push(t.call_method0("data_ptr")?.extract::<u64>()?);
        ext_in.push((
            d.shape.iter().product::<usize>() * d.dtype.size(),
            d.dtype.name(),
        ));
        held.push(t);
    }
    let (mut outs, mut out_ptrs, mut ext_out) = (Vec::new(), Vec::new(), Vec::new());
    for o in &p.outputs {
        let (t, ptr) = empty(py, &o.shape, o.dtype.name(), &device)?;
        out_ptrs.push(ptr);
        ext_out.push((
            o.shape.iter().product::<usize>() * o.dtype.size(),
            o.dtype.name(),
        ));
        outs.push((o.key.clone(), t));
    }
    let b = parsed.len();
    // int32 (B,) codes, padded to 8 bytes, then two float64 aux per item.
    let cells = if p.status {
        Some(empty(py, &[2 * b.div_ceil(2) + 4 * b], "int32", &device)?)
    } else {
        None
    };
    let (ws, ws_ptr) = empty(py, &[need.max(1)], "uint8", &device)?;
    let record: (u64, i32, i32) = if p.status {
        let reserve = RESERVE.get_or_try_init(py, || {
            let m = py.import("spectramr_io.gpu_status")?;
            m.getattr("reserve").map(Bound::unbind)
        })?;
        let per = PyTuple::new(py, &items)?;
        let kw = PyDict::new(py);
        kw.set_item("image", image)?;
        let (t, op, call): (Bound<'py, PyAny>, i32, i32) = reserve
            .bind(py)
            .call((name, ids, &device, per), Some(&kw))?
            .extract()?;
        (record_ptr(&t, ordinal)?, op, call)
    } else {
        (0, 0, 0)
    };
    let st = cells.as_ref().map_or(0, |c| c.1);
    let st_bytes = if p.status {
        8 * b.div_ceil(2) + 16 * b
    } else {
        0
    };
    py.detach(|| {
        let bufs = Buffers {
            inputs: &in_ptrs,
            outputs: &out_ptrs,
            status: st,
            workspace: (ws_ptr, need.max(1)),
            record,
            extents: Some(Extents {
                inputs: &ext_in,
                outputs: &ext_out,
                status: st_bytes,
            }),
        };
        if piece {
            piece_apply(&call, (ordinal, stream), &bufs, (&p, need))
        } else {
            cuda::apply(&call, (ordinal, stream), &bufs, (&p, need))
        }
    })
    .map_err(err)?;
    drop((ws, held)); // the caching allocator reuses them only after the stream's queued work
    let host = p
        .host
        .iter()
        .map(|(k, v)| {
            let vals = v.iter().map(|m| meta_out(py, m, As::Python));
            Ok((k.clone(), vals.collect::<PyResult<Vec<_>>>()?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let reads = p.reads.clone();
    Ok((
        reads,
        outs,
        cells.map(|c| c.0),
        host,
        p.drops,
        p.like,
        p.warnings,
        record.2,
    ))
}

/// `piece=True`: a stage written but not yet registered, reached only in parity builds.
#[cfg(feature = "parity")]
fn piece_plan(call: &Call, device: i32) -> crate::core::error::Result<(device::Plan, usize)> {
    cuda::plan_piece(call, device)
}

#[cfg(not(feature = "parity"))]
fn piece_plan(call: &Call, _: i32) -> crate::core::error::Result<(device::Plan, usize)> {
    Err(unpieced(call))
}

#[cfg(feature = "parity")]
fn piece_apply(
    call: &Call,
    at: (i32, u64),
    bufs: &Buffers,
    planned: (&device::Plan, usize),
) -> crate::core::error::Result<()> {
    cuda::apply_piece(call, at, bufs, planned)
}

#[cfg(not(feature = "parity"))]
fn piece_apply(
    call: &Call,
    _: (i32, u64),
    _: &Buffers,
    _: (&device::Plan, usize),
) -> crate::core::error::Result<()> {
    Err(unpieced(call))
}

#[cfg(not(feature = "parity"))]
fn unpieced(call: &Call) -> crate::core::error::Error {
    crate::core::error::Error::Value(format!(
        "{}: unregistered pieces run only in parity builds",
        call.name
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_stage_run, m)?)
}
