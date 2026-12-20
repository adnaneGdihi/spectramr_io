//! Launch of `kt.cu`: the k-t Gaussian variable-density masks of `masks::kt`, drawn and selected
//! on the device from the stream's uniforms (no host mask, no host copy).

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// Threads per frame block.
const BLOCK: u32 = 256;

/// The centre box and clamp of a launch: rows, columns, `2 sigma^2`, the uniform clamp.
pub struct Kt {
    pub rows: (usize, usize),
    pub cols: (usize, usize),
    pub two_s2: f32,
    pub clamp: (f32, f32),
    /// A 1-D `(ky,)` grid (`w == 1`): the density has no second axis.
    pub line: bool,
}

/// `frames` masks (`1.0f` sampled, `frames * h * w` `f32` at `out`) of an `(h, w)` grid with
/// `budget` samples each, from the uniforms `start + f * h * w + i` of the stream `seed`:
/// bitwise `KtMask::mask` on `fill_uniform_f32(start)`.
pub fn mask(
    l: &Launch,
    (seed, start): (u64, u64),
    (h, w): (usize, usize),
    budget: usize,
    k: &Kt,
    frames: usize,
    out: u64,
) -> Result<()> {
    let mut a = [
        Arg::L(seed),
        Arg::L(start),
        u(h),
        u(w),
        u(budget),
        u(k.rows.0),
        u(k.rows.1),
        u(k.cols.0),
        u(k.cols.1),
        Arg::F(k.two_s2),
        Arg::F(k.clamp.0),
        Arg::F(k.clamp.1),
        Arg::U(u32::from(k.line)),
        Arg::P(out),
    ];
    l.run("kt_mask", (frames as u32, 1), BLOCK, &mut a)
}
