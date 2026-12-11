//! The device status record's one fold kernel, shared by every CUDA launcher (Subject stages,
//! degrade ops): after an op writes its per-item `int32` codes, `fold` writes the first failing
//! item, its code and its two aux slots into the device record `[failed, op, item, code, call,
//! pad, aux]` if that record holds
//! no earlier failure. One block on the caller's stream; no sync, no host copy.
//!
//! Python reserves `(record pointer, op id, call id)` with `gpu_status.reserve(name, ids, device)`
//! before the launch and calls `gpu_status.landed(device)` after it (pinned copy plus event).

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static STATUS: Module = Module {
    name: "status.cu",
    source: include_str!("status.cu"),
    kernels: &["st_fold"],
};

/// `(record pointer, op id, call id)` from `gpu_status.reserve`; a null pointer folds nothing.
pub type Record = (u64, i32, i32);

/// Fold the `n` codes at `status` (and their float64 aux pairs at `aux`, or 0) into `record`
/// (`int32 [10]`) on `ordinal`'s `stream`.
pub fn fold(
    (ordinal, stream): (i32, u64),
    (status, aux): (u64, u64),
    n: usize,
    record: Record,
) -> Result<()> {
    let (rec, op, call) = record;
    if rec == 0 || status == 0 || n == 0 {
        return Ok(());
    }
    let n = u32::try_from(n).map_err(|_| Error::Unsupported(format!("{n} status codes")))?;
    let l = Launch::new(&STATUS, ordinal, stream)?;
    let mut args = [
        Arg::P(status),
        Arg::U(n),
        Arg::P(rec),
        Arg::U(op as u32),
        Arg::U(call as u32),
        Arg::P(aux),
    ];
    l.run("st_fold", (1, 1), 256, &mut args)
}
