//! Batched Hermitian eigendecomposition on CUDA tensors (`--features cuda`): parallel cyclic
//! Jacobi (`eigh_jacobi.cu`), one group of lanes per matrix in shared memory, for `n <= 32` (coil
//! counts), complex64 in float32 and complex128 in float64. torch owns `a`, `w` and `v`; the
//! kernel is enqueued on torch's stream and nothing is allocated, copied to the host or
//! synchronised here. Not the coil stages' `subject/coils/eigh.cu`, which ports the host's
//! Householder/QL statement for statement (bitwise the host, float64, one thread per matrix over a
//! global workspace of `2 n^2 + 3 n` words each) and stays the owner inside those stages.

use crate::backend::cuda::runtime::common::{MAX_BLOCKS, blocks_1d};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static MODULE: Module = Module {
    name: "eigh_jacobi.cu",
    source: concat!(
        include_str!("runtime/fconst.cuh"),
        include_str!("eigh_jacobi.cu")
    ),
    kernels: &[
        "eigh_c64_4",
        "eigh_c64_8",
        "eigh_c64_16",
        "eigh_c64_32",
        "eigh_c128_4",
        "eigh_c128_8",
        "eigh_c128_16",
        "eigh_c128_32",
    ],
};

/// The largest matrix the kernel takes (one warp holds one matrix).
pub const MAX_N: usize = 32;
/// Sweeps before the loop stops unconverged; the n <= 32 cases converge in at most 9.
const MAX_SWEEPS: u32 = 30;

/// `(lanes per matrix, matrices per block)` of the kernel for `n` (float32 or float64 data).
fn shape(n: usize, wide: bool) -> (usize, usize) {
    let lanes = [4, 8, 16, 32]
        .into_iter()
        .find(|&l| n <= l)
        .unwrap_or(MAX_N);
    let groups = match (lanes, wide) {
        (4, false) => 64,
        (8, false) | (4, true) => 32,
        (8, true) => 16,
        (16, false) => 8,
        (16, true) => 4,
        (_, false) => 2,
        (_, true) => 1,
    };
    (lanes, groups)
}

/// Eigenvalues of the `batch` Hermitian `n x n` matrices at `a` (lower triangle read) into `w`
/// `(batch, n)` ascending and the eigenvectors into the columns of `v` `(batch, n, n)`, on
/// `device`'s `stream`. `wide` selects complex128 / float64 over complex64 / float32.
pub fn eigh(
    wide: bool,
    (device, stream): (i32, u64),
    a: u64,
    w: u64,
    v: u64,
    batch: usize,
    n: usize,
) -> Result<()> {
    eigh_within(MAX_SWEEPS, wide, (device, stream), [a, w, v], batch, n)
}

/// [`eigh`] with another sweep limit, so a test can force a matrix not to converge.
pub(crate) fn eigh_within(
    max_sweeps: u32,
    wide: bool,
    (device, stream): (i32, u64),
    [a, w, v]: [u64; 3],
    batch: usize,
    n: usize,
) -> Result<()> {
    if n > MAX_N {
        return Err(Error::Unsupported(format!(
            "the CUDA eigh takes n <= {MAX_N}, got {n}"
        )));
    }
    if n == 0 || batch == 0 {
        return Ok(());
    }
    check_buffers(wide, [a, w, v], batch, n)?;
    let (lanes, groups) = shape(n, wide);
    let l = Launch::new(&MODULE, device, stream)?;
    let blocks = blocks_1d(batch as u64, groups as u32, MAX_BLOCKS);
    let name = format!("eigh_{}_{lanes}", if wide { "c128" } else { "c64" });
    let mut args = [
        Arg::P(a),
        Arg::P(w),
        Arg::P(v),
        Arg::L(batch as u64),
        Arg::U(n as u32),
        Arg::U(max_sweeps),
    ];
    l.run(&name, (blocks, 1), (lanes * groups) as u32, &mut args)
}

/// `a` `(batch, n, n)`, `w` `(batch, n)` and `v` `(batch, n, n)` are disjoint and aligned.
pub(super) fn check_buffers(wide: bool, [a, w, v]: [u64; 3], batch: usize, n: usize) -> Result<()> {
    let real = if wide { 8 } else { 4 };
    let bytes = |elem: usize, per: usize| (batch * per * elem) as u64;
    let (am, wm) = (bytes(2 * real, n * n), bytes(real, n));
    let overlap = |p: u64, pn: u64, q: u64, qn: u64| p < q + qn && q < p + pn;
    if overlap(a, am, w, wm) || overlap(a, am, v, am) || overlap(w, wm, v, am) {
        return Err(Error::Value("eigh: a, w and v must not overlap".into()));
    }
    let align = real as u64;
    if !a.is_multiple_of(align) || !v.is_multiple_of(align) || !w.is_multiple_of(align) {
        return Err(Error::Value(format!(
            "eigh buffers must be {align}-byte aligned"
        )));
    }
    Ok(())
}
