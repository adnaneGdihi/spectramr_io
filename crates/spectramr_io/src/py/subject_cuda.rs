//! CUDA Subject-stage bindings (`--features cuda`): a batch's tensors as `(key, shape, dtype)`
//! plus their `data_ptr()` integers, torch's ordinal and `cuda_stream`.
//! `spectramr_io.gpu_stage.stage` allocates the declared outputs, the status vector and the
//! workspace through torch. `gpu_init` must run first.

use super::super::backend::cuda::subject::{self as cuda, Buffers, Extents};
use super::super::core::dtype::DType;
use super::super::core::meta::Meta;
use super::super::sample::args::{Res, Ty};
use super::super::transforms::device::{self, Call, TensorDesc};
use super::super::transforms::stage_kinds;
use super::classes::core_handles::handle_of;
use super::classes::lift_entries::borrow_tensor;
use super::classes::meta_py::{As, meta_out};
use super::classes::stage_args::{given_of, meta_pair};
use super::cuda_arg::{Buf, buf};
use super::plane::err;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Entries = Vec<Vec<(String, Meta)>>;
/// Each item's resources (core handles).
type Resources = Vec<Vec<(String, Res)>>;
/// A planned output: `(key, shape, dtype)`.
type Out = (String, Vec<usize>, &'static str);

fn descs(inputs: Vec<(String, Vec<usize>, String)>) -> PyResult<Vec<(String, TensorDesc)>> {
    inputs
        .into_iter()
        .map(|(k, shape, dt)| {
            let dtype = DType::from_name(&dt)
                .ok_or_else(|| PyTypeError::new_err(format!("{k}: unknown dtype {dt:?}")))?;
            Ok((k, TensorDesc { shape, dtype }))
        })
        .collect()
}

fn entries(v: &[Bound<'_, PyDict>]) -> PyResult<Entries> {
    v.iter().map(given_of).collect()
}

/// Each item's options, with its core handles and the tensor lists its spec types `ArrayList`
/// (a shell's read echoes) split off as resources (`Args::with_resources`). The lists are copied
/// to owned host arrays: the plan packs their bytes into its upload.
fn split(name: &str, v: &[Bound<'_, PyDict>]) -> PyResult<(Entries, Resources)> {
    let spec = stage_kinds::row(name).map(|r| r.build.spec);
    let listed = |k: &str| {
        spec.is_some_and(|s| {
            s.options
                .iter()
                .any(|o| o.name == k && matches!(o.ty, Ty::ArrayList))
        })
    };
    let (mut items, mut res) = (Vec::new(), Vec::new());
    for d in v {
        let (mut given, mut held) = (Vec::new(), Vec::new());
        for (k, val) in d.iter() {
            let k = k.extract::<String>()?;
            if listed(&k) && !val.is_none() {
                let mut keep = Vec::new();
                let mut out = Vec::new();
                for (i, t) in val.try_iter()?.enumerate() {
                    out.push(borrow_tensor(&t?, &format!("{k}[{i}]"), &mut keep)?.into_owned());
                }
                held.push((k, Res::ArrayList(out)));
                continue;
            }
            match handle_of(&k, &val) {
                Ok(Some(h)) => held.push((k, Res::Core(h))),
                Ok(None) => {}
                Err(_) => {
                    let m = meta_pair(&k, &val)?;
                    given.push((k, m));
                }
            }
        }
        items.push(given);
        res.push(held);
    }
    Ok((items, res))
}

/// Every stage name the CUDA backend runs on a batch dict.
#[pyfunction]
fn gpu_stage_ops() -> Vec<&'static str> {
    cuda::names()
}

/// The host's text for status `code` of item `file_id`, from the item's aux slots and options
/// (the dict the launch took for that item).
#[pyfunction]
#[pyo3(signature = (name, code, file_id, aux=(0.0, 0.0), item=None))]
fn gpu_stage_message(
    name: &str,
    code: i32,
    file_id: &str,
    aux: (f64, f64),
    item: Option<Bound<'_, PyDict>>,
) -> PyResult<String> {
    let (items, _) = split(name, item.as_slice())?;
    let m = device::MsgCtx {
        aux: [aux.0, aux.1],
        file_id,
        item: items.first().map_or(&[], Vec::as_slice),
    };
    Ok(device::message(name, code, &m))
}

/// The status codes stage `name` writes, with their reasons.
/// The per-item stamps stage `name` reads under `items`' options; the caller forwards each from
/// the batch as item meta.
#[pyfunction]
fn gpu_stage_stamps(name: &str, items: Vec<Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
    let (items, _) = split(name, &items)?;
    device::stamps(name, &items).map_err(err)
}

#[pyfunction]
fn gpu_stage_reasons(name: &str) -> Vec<(i32, i32, &'static str)> {
    device::reasons(name).to_vec()
}

/// The reason for status `code` of stage `name`; a code outside every range raises.
#[pyfunction]
fn gpu_stage_reason(name: &str, code: i32) -> PyResult<&'static str> {
    device::reason(name, code).map_err(err)
}

/// `(reads, outputs, status, workspace bytes, host entries, drops)` of stage `name` on a batch
/// with these tensors; a host entry is `(key, B values)`, `drops` the keys the stage consumes.
#[pyfunction]
#[pyo3(signature = (name, inputs, items, meta, device, image="input", seeds=None, piece=false))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn gpu_stage_plan<'py>(
    py: Python<'py>,
    name: &str,
    inputs: Vec<(String, Vec<usize>, String)>,
    items: Vec<Bound<'_, PyDict>>,
    meta: Vec<Bound<'_, PyDict>>,
    device: i32,
    image: &str,
    seeds: Option<Vec<u64>>,
    piece: bool,
) -> PyResult<(
    Vec<String>,
    Vec<Out>,
    bool,
    usize,
    Vec<(String, Vec<Bound<'py, PyAny>>)>,
    Vec<String>,
    Vec<(String, String, String)>,
    Vec<String>,
)> {
    let (inputs, (items, res), meta) = (descs(inputs)?, split(name, &items)?, entries(&meta)?);
    let call = Call {
        name,
        inputs: &inputs,
        items: &items,
        meta: &meta,
        seeds: seeds.as_deref(),
        image,
        res: &res,
    };
    let (p, bytes) = if piece {
        piece_plan(&call, device)
    } else {
        cuda::plan(&call, device)
    }
    .map_err(err)?;
    let outs = p
        .outputs
        .into_iter()
        .map(|o| (o.key, o.shape, o.dtype.name()))
        .collect();
    let host = p
        .host
        .iter()
        .map(|(k, v)| {
            let vals = v.iter().map(|m| meta_out(py, m, As::Python));
            Ok((k.clone(), vals.collect::<PyResult<Vec<_>>>()?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((
        p.reads, outs, p.status, bytes, host, p.drops, p.like, p.warnings,
    ))
}

/// Stage `name` on the batch: the read tensors `reads` and the planned output tensors `outputs`
/// (plan order), the status cells `status` (None when the plan has none), enqueued on `stream`.
/// Every tensor is held to the plan in Rust before anything runs (`subject::check`).
#[pyfunction]
#[pyo3(signature = (name, device, stream, inputs, items, meta, reads, outputs, status, workspace, image="input", seeds=None, record=(0, 0, 0), piece=false))]
#[allow(clippy::too_many_arguments)]
fn gpu_stage_apply(
    py: Python<'_>,
    name: &str,
    device: i32,
    stream: u64,
    inputs: Vec<(String, Vec<usize>, String)>,
    items: Vec<Bound<'_, PyDict>>,
    meta: Vec<Bound<'_, PyDict>>,
    reads: Vec<Bound<'_, PyAny>>,
    outputs: Vec<Bound<'_, PyAny>>,
    status: Option<Bound<'_, PyAny>>,
    workspace: &Bound<'_, PyAny>,
    image: &str,
    seeds: Option<Vec<u64>>,
    record: (u64, i32, i32),
    piece: bool,
) -> PyResult<()> {
    let (inputs, (items, res), meta) = (descs(inputs)?, split(name, &items)?, entries(&meta)?);
    let tensors = |v: &[Bound<'_, PyAny>], what: &str| -> PyResult<Vec<Buf>> {
        let at = |(k, t): (usize, &Bound<'_, PyAny>)| buf(t, &format!("{what}[{k}]"), device, None);
        v.iter().enumerate().map(at).collect()
    };
    let (rb, ob) = (tensors(&reads, "reads")?, tensors(&outputs, "outputs")?);
    let st = status
        .map(|t| buf(&t, "status", device, Some("<i4")))
        .transpose()?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    let (in_ptrs, out_ptrs): (Vec<u64>, Vec<u64>) = (
        rb.iter().map(|b| b.ptr).collect(),
        ob.iter().map(|b| b.ptr).collect(),
    );
    let ext_in: Vec<(usize, &'static str)> = rb.iter().map(|b| (b.bytes, b.dtype)).collect();
    let ext_out: Vec<(usize, &'static str)> = ob.iter().map(|b| (b.bytes, b.dtype)).collect();
    py.detach(|| {
        let call = Call {
            name,
            inputs: &inputs,
            items: &items,
            meta: &meta,
            seeds: seeds.as_deref(),
            image,
            res: &res,
        };
        let bufs = Buffers {
            inputs: &in_ptrs,
            outputs: &out_ptrs,
            status: st.map_or(0, |b| b.ptr),
            workspace: (ws.ptr, ws.bytes),
            record,
            extents: Some(Extents {
                inputs: &ext_in,
                outputs: &ext_out,
                status: st.map_or(0, |b| b.bytes),
            }),
        };
        if piece {
            piece_apply(&call, (device, stream), &bufs)
        } else {
            cuda::apply(&call, (device, stream), &bufs)
        }
    })
    .map_err(err)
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
fn piece_apply(call: &Call, at: (i32, u64), bufs: &Buffers) -> crate::core::error::Result<()> {
    cuda::apply_piece(call, at, bufs)
}

#[cfg(not(feature = "parity"))]
fn piece_apply(call: &Call, _: (i32, u64), _: &Buffers) -> crate::core::error::Result<()> {
    Err(unpieced(call))
}

#[cfg(not(feature = "parity"))]
fn unpieced(call: &Call) -> crate::core::error::Error {
    crate::core::error::Error::Value(format!(
        "{}: unregistered pieces run only in parity builds",
        call.name
    ))
}

/// Device probe `name` (`subject::probe::PROBES`) over `n` values of the tensor `x` into the
/// tensor `out`, each held to the probe's bytes (parity builds).
#[cfg(feature = "parity")]
#[pyfunction]
fn gpu_probe(
    py: Python<'_>,
    name: &str,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<()> {
    let (_, i, o) = cuda::PROBES
        .iter()
        .find(|(k, _, _)| *k == name)
        .copied()
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no device probe {name:?}"))
        })?;
    let x = super::cuda_arg::at_least(buf(x, "x", device, None)?, i * n, "x")?;
    let out = super::cuda_arg::at_least(buf(out, "out", device, None)?, o * n, "out")?;
    py.detach(|| cuda::probe(name, (device, stream), (x, out), n))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(gpu_probe, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_ops, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_message, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_reason, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_stamps, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_plan, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_apply, m)?)
}
