//! The stage's caller buffers against its plan, before anything is enqueued: each tensor holds
//! at least the bytes and the dtype the plan needs (from the tensors themselves, the binding's
//! [`Extents`]), and each address lies in one allocation on the call's device (the driver's
//! record, which also covers a stage's internal sub-buffers).

use super::{Buffers, MODULE};
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan};

/// What the caller's tensors hold, read from the tensors themselves: each read's and each
/// output's `(bytes, dtype name)` in plan order, and the status cells' bytes.
pub struct Extents<'a> {
    pub inputs: &'a [(usize, &'static str)],
    pub outputs: &'a [(usize, &'static str)],
    pub status: usize,
}

/// The status cells: `b` int32 codes, padded to 8 bytes, then two float64 aux per item.
pub(super) fn status_bytes(b: usize) -> usize {
    8 * b.div_ceil(2) + 16 * b
}

fn holds(what: &str, (bytes, dtype): (usize, &str), need: usize, want: DType) -> Result<()> {
    if dtype != want.name() {
        return Err(Error::Value(format!(
            "{what}: the tensor is {dtype}, the plan needs {}",
            want.name()
        )));
    }
    if bytes < need {
        return Err(Error::Value(format!(
            "{what}: the tensor holds {bytes} bytes, the plan needs {need}"
        )));
    }
    Ok(())
}

fn against_plan(p: &Plan, call: &Call, e: &Extents) -> Result<()> {
    if e.inputs.len() != p.reads.len() || e.outputs.len() != p.outputs.len() {
        return Err(Error::Value(format!(
            "{}: {} input and {} output tensors for a plan of {} and {}",
            call.name,
            e.inputs.len(),
            e.outputs.len(),
            p.reads.len(),
            p.outputs.len()
        )));
    }
    for (key, &got) in p.reads.iter().zip(e.inputs) {
        let d = call
            .inputs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, d)| d)
            .ok_or_else(|| Error::Value(format!("{}: no tensor {key:?} given", call.name)))?;
        let need = d.shape.iter().product::<usize>() * d.dtype.size();
        holds(key, got, need, d.dtype)?;
    }
    for (o, &got) in p.outputs.iter().zip(e.outputs) {
        let need = o.shape.iter().product::<usize>() * o.dtype.size();
        holds(&o.key, got, need, o.dtype)?;
    }
    if p.status && e.status < status_bytes(call.items.len()) {
        return Err(Error::Value(format!(
            "status: the tensor holds {} bytes, the plan needs {}",
            e.status,
            status_bytes(call.items.len())
        )));
    }
    Ok(())
}

/// The tensors against the plan, then every address against the driver's allocation.
pub(super) fn buffers(p: &Plan, call: &Call, at: (i32, u64), bufs: &Buffers) -> Result<()> {
    if let Some(e) = &bufs.extents {
        against_plan(p, call, e)?;
    }
    let l = Launch::new(&MODULE, at.0, at.1)?;
    for (key, &ptr) in p.reads.iter().zip(bufs.inputs) {
        let d = call.inputs.iter().find(|(k, _)| k == key).map(|(_, d)| d);
        let need = d.map_or(0, |d| d.shape.iter().product::<usize>() * d.dtype.size());
        l.check_extent(ptr, need, key)?;
    }
    for (o, &ptr) in p.outputs.iter().zip(bufs.outputs) {
        let need = o.shape.iter().product::<usize>() * o.dtype.size();
        l.check_extent(ptr, need, &o.key)?;
    }
    l.check_extent(bufs.workspace.0, bufs.workspace.1, "workspace")?;
    if p.status {
        l.check_extent(bufs.status, status_bytes(call.items.len()), "status")?;
    }
    Ok(())
}
