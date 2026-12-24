//! The CUDA Hermitian eigh above [`MAX_N`](super::eigh_jacobi::MAX_N) (`eigh_large.cu`): the coil
//! stages' `eb_run`, one block per matrix in float64, complex64 or complex128 in and out. The workspace is the
//! caller's (torch's) and serves [`BATCH`] matrices; a larger batch runs as successive launches on
//! the stream, so nothing is allocated, copied to the host or synchronised here.

use crate::backend::cuda::eigh_jacobi::{self, check_buffers};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static MODULE: Module = Module {
    name: "eigh_large.cu",
    source: concat!(
        include_str!("runtime/fconst.cuh"),
        include_str!("runtime/hypot64.cu"),
        include_str!("subject/coils/la.cu"),
        include_str!("subject/coils/eigh.cu"),
        include_str!("subject/coils/eigh_blk.cu"),
        include_str!("eigh_large.cu")
    ),
    kernels: &["eigh_large_c64", "eigh_large_c128"],
};

/// Matrices per launch, which bounds the workspace whatever the batch.
const BATCH: usize = 1024;

/// Bytes of workspace for `batch` `n x n` matrices of either precision (`eb_words` of `eigh_blk.cu`).
pub fn scratch_bytes(batch: usize, n: usize) -> usize {
    batch.min(BATCH) * (2 * n * n + 7 * n + 8) * 16
}

/// [`eigh_jacobi::eigh`](super::eigh_jacobi::eigh) for `n > 32`; `scratch` holds
/// [`scratch_bytes`] bytes, 16-byte aligned, and overlaps none of `a`, `w` and `v`.
pub fn eigh(
    wide: bool,
    (device, stream): (i32, u64),
    [a, w, v, scratch]: [u64; 4],
    batch: usize,
    n: usize,
) -> Result<()> {
    eigh_where(wide, (device, stream), [a, w, v, scratch], 0, batch, n)
}

/// Any size: the Jacobi kernel up to its `MAX_N`, which takes every matrix (the unflagged results
/// are not read) and ignores the scratch, else [`eigh_where`].
pub fn eigh_any(
    wide: bool,
    at: (i32, u64),
    [a, w, v, scratch]: [u64; 4],
    flags: u64,
    batch: usize,
    n: usize,
) -> Result<()> {
    if n <= eigh_jacobi::MAX_N {
        return eigh_jacobi::eigh(wide, at, a, w, v, batch, n);
    }
    eigh_where(wide, at, [a, w, v, scratch], flags, batch, n)
}

/// [`eigh`] of the matrices whose float64 flag at `flags` is nonzero; `flags` 0 takes every one.
pub fn eigh_where(
    wide: bool,
    (device, stream): (i32, u64),
    [a, w, v, scratch]: [u64; 4],
    flags: u64,
    batch: usize,
    n: usize,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }
    check_buffers(wide, [a, w, v], batch, n)?;
    if scratch == 0 || !scratch.is_multiple_of(16) {
        return Err(Error::Value(
            "eigh scratch must be a 16-byte aligned buffer".into(),
        ));
    }
    let n32 = u32::try_from(n).map_err(|_| Error::Unsupported(format!("eigh: n = {n}")))?;
    let block = n.next_multiple_of(32).min(256) as u32;
    let l = Launch::new(&MODULE, device, stream)?;
    for first in (0..batch).step_by(BATCH) {
        let mut args = [
            Arg::P(a),
            Arg::P(w),
            Arg::P(v),
            Arg::P(scratch),
            Arg::L(first as u64),
            Arg::U(n32),
            Arg::P(flags),
        ];
        let blocks = (batch - first).min(BATCH) as u32;
        let name = if wide {
            "eigh_large_c128"
        } else {
            "eigh_large_c64"
        };
        l.run(name, (blocks, 1), block, &mut args)?;
    }
    Ok(())
}
