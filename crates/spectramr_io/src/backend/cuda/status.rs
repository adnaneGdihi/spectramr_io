//! The device status record's one fold kernel, shared by every CUDA launcher (Subject stages,
//! stage transforms, degrade ops). After an op writes its per-item `int32` codes, `fold` writes
//! into the device record, two halves of `[flag, op, item, code, call, pad, aux]`:
//! - a positive code is an error: the first erring item, its code and its two aux slots go to
//!   the first half if that half holds no earlier error;
//! - a negative code is a warning (the host warns and carries on): the first warning item goes
//!   to the second half if that half holds no earlier warning.
//!
//! `gpu_status.check` raises the first half and warns the second with the host's text, so a
//! warning never stops the batch and never masks an error. One block on the caller's stream; no
//! sync, no host copy.
//!
//! Python reserves `(record tensor, op id, call id)` with `gpu_status.reserve(name, ids, device)`
//! before the launch (the binding checks the tensor and passes its address here) and calls `gpu_status.landed(device)` after it (pinned copy plus event).

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static STATUS: Module = Module {
    name: "status.cu",
    source: concat!(
        include_str!("runtime/reduce.cuh"),
        include_str!("status.cu")
    ),
    kernels: &["st_fold"],
};

/// `(record pointer, op id, call id)`; a null pointer folds nothing.
pub type Record = (u64, i32, i32);

/// The record's bytes: `int32 [20]`, the error half then the warning half, each
/// `[flag, op, item, code, call, pad]` then two float64 aux.
pub const RECORD_BYTES: usize = 80;

/// The aux pairs of a `b`-item status vector at `status`: float64 from byte `8 ceil(B / 2)`, as
/// Python allocates them (0 without a status).
pub fn aux_of(status: u64, b: usize) -> u64 {
    if status == 0 {
        0
    } else {
        status + (4 * b).div_ceil(8) as u64 * 8
    }
}

/// Fold the `n` codes at `status` (and their float64 aux pairs at `aux`, or 0) into `record`
/// (`int32 [20]`) on `ordinal`'s `stream`.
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
