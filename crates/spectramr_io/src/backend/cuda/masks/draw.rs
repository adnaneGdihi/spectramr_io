//! Launches of `draw.cu`: device pointers in, device pointers out, nothing synchronised.

use crate::backend::cuda::runtime::common::{BLOCK, grid_1d, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// `batch` permutations of `0..n` into `out` (`batch * n` u32): chain `b` is permutation number
/// `indices[b]` of the stream `seeds[b]` (`Stream::permutation_into`).
pub fn perm(l: &Launch, seeds: u64, indices: u64, out: u64, n: usize, batch: usize) -> Result<()> {
    let mut a = [Arg::P(seeds), Arg::P(indices), Arg::P(out), u(n), u(batch)];
    l.run("dr_perm", grid_1d(batch), BLOCK, &mut a)
}

/// The `n` keys of sample `index` of the stream `seed` over the weights at `w` (`f64`), into
/// `out` (`Stream::weighted_keys_into`).
pub fn keys(l: &Launch, seed: u64, index: u64, w: u64, out: u64, n: usize) -> Result<()> {
    let mut a = [Arg::L(seed), Arg::L(index), Arg::P(w), Arg::P(out), u(n)];
    l.run("dr_keys", grid_1d(n), BLOCK, &mut a)
}

/// `batch` draws below `n >= 1`: `out[b]` is draw `indices[b]` of the stream `seeds[b]`
/// (`Stream::fill_below`).
pub fn below(l: &Launch, seeds: u64, indices: u64, n: u64, out: u64, batch: usize) -> Result<()> {
    let mut a = [
        Arg::P(seeds),
        Arg::P(indices),
        Arg::L(n),
        Arg::P(out),
        u(batch),
    ];
    l.run("dr_below", grid_1d(batch), BLOCK, &mut a)
}
