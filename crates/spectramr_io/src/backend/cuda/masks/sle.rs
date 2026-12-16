//! Launch of `sle.cu`: the SLE budget masks of `masks::sle::sle_budget` drawn on the device, one
//! block per mask, with the shots used and a status per mask.

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// Shots drawn per batch (`sle::BATCH`).
pub const BATCH: usize = 16;

/// Threads per block (`SLE_BLOCK`).
const BLOCK: u32 = 256;

/// Bytes of scratch one mask needs at `steps` steps per shot.
pub fn scratch_bytes(steps: usize) -> usize {
    BATCH * (steps * 28 + (steps + 1) * 4)
}

/// The geometry of a launch: grid, steps per shot, the shot cap and kappa.
pub struct Sle {
    pub grid: (usize, usize),
    pub steps: usize,
    pub max_traces: usize,
    pub kappa: f64,
}

/// `batch` masks (`batch * h * w` bytes at `out`): mask `b` holds `n_points[b]` bins of
/// `allowed` (`batch * h * w` bytes, or 0 for all) drawn from the stream `seeds[b]`
/// (`sle_budget`, bitwise). `shots[b]` is the shots used; `status[b]` 0, 1 `n_points` over the
/// allowed bins, 2 the shot cap reached first.
#[allow(clippy::too_many_arguments)]
pub fn budget(
    l: &Launch,
    (seeds, n_points, allowed): (u64, u64, u64),
    g: &Sle,
    (out, scratch, shots, status): (u64, u64, u64, u64),
    batch: usize,
) -> Result<()> {
    let mut a = [
        Arg::P(seeds),
        Arg::P(n_points),
        Arg::P(allowed),
        u(g.grid.0),
        u(g.grid.1),
        u(g.steps),
        u(g.max_traces),
        Arg::D(g.kappa),
        Arg::P(out),
        Arg::P(scratch),
        Arg::P(shots),
        Arg::P(status),
    ];
    l.run("sle_budget", (batch as u32, 1), BLOCK, &mut a)
}
