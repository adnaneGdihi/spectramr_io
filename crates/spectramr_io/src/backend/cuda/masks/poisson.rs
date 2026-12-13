//! Launches of `poisson.cu`: device pointers in, device pointers out, nothing synchronised. One
//! thread replays one mask's host sequence, so a launch is `batch` threads in blocks of 32.

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// Threads per block: one mask per thread, so small blocks spread over the multiprocessors.
const BLOCK: u32 = 32;

/// `u32` words of scratch one `h x w` mask needs (`order`, `picked` and the blocked bytes).
pub fn scratch_words(hw: usize) -> usize {
    2 * hw + hw.div_ceil(4)
}

/// Masks `first + b`, `b < batch`, of the stream `seed` over `support` and `calib` (`h * w` bytes
/// each) into `out` (`batch * h * w` bytes): bitwise `poisson::draw_batch_into`. `status[b]` is 0,
/// or 1 calib outside support, 2 calib fills `count`, 3 `count` over the supported bins;
/// `topups[b]` the bins added to a short saturated set.
#[allow(clippy::too_many_arguments)]
pub fn masks(
    l: &Launch,
    (support, calib): (u64, u64),
    (h, w): (usize, usize),
    (count, radius, slope): (usize, f64, f64),
    (seed, first): (u64, u64),
    (out, scratch, status, topups): (u64, u64, u64, u64),
    batch: usize,
) -> Result<()> {
    let mut a = [
        Arg::P(support),
        Arg::P(calib),
        u(h),
        u(w),
        u(count),
        Arg::D(radius),
        Arg::D(slope),
        Arg::L(seed),
        Arg::L(first),
        Arg::P(out),
        Arg::P(scratch),
        Arg::P(status),
        Arg::P(topups),
        u(batch),
    ];
    l.run(
        "po_masks",
        (batch.div_ceil(BLOCK as usize) as u32, 1),
        BLOCK,
        &mut a,
    )
}

/// The bisected radius (`bisect_radius`) of the bins of `support` outside `calib` for `need` kept
/// bins into `out` (one `f64`); `scratch` is [`scratch_words`] words, `kept` `h * w` bytes.
#[allow(clippy::too_many_arguments)]
pub fn radius(
    l: &Launch,
    (support, calib): (u64, u64),
    (h, w): (usize, usize),
    (need, slope): (usize, f64),
    (scratch, kept, out): (u64, u64, u64),
) -> Result<()> {
    let mut a = [
        Arg::P(support),
        Arg::P(calib),
        u(h),
        u(w),
        u(need),
        Arg::D(slope),
        Arg::P(scratch),
        Arg::P(kept),
        Arg::P(out),
    ];
    l.run("po_radius", (1, 1), 1, &mut a)
}
