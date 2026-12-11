//! The grid DFT of the CUDA NUFFT on the shared plan cache (`kernels::cuda::plan`): the work
//! area is a caller-owned slice of a torch workspace, so the transform allocates nothing.

use crate::backend::cuda::nufft::Launch;
use crate::backend::cuda::runtime::plan;
use crate::core::error::Result;

/// Work-area bytes [`fft_grids`] needs for `items` grids of `(k0, k1)` on `ordinal`.
pub fn work_bytes(
    l: &Launch,
    ordinal: i32,
    (k0, k1): (usize, usize),
    items: usize,
) -> Result<usize> {
    plan::work_bytes(l, ordinal, k0, k1, items)
}

/// The unnormalised 2-D DFT of `items` grids in place on the stream (`inverse`: `e^{+i}`), with
/// `work` (at least [`work_bytes`]) as the work area.
pub fn fft_grids(
    l: &Launch,
    ordinal: i32,
    grid: u64,
    k: (usize, usize),
    items: usize,
    work: (u64, usize),
    inverse: bool,
) -> Result<()> {
    plan::fft2(l, ordinal, k, items, grid, grid, work, inverse)
}
