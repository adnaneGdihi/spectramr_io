//! The launch helpers every CUDA launcher shares: the default block, the workspace alignment and
//! the `u32` kernel argument. `u` never truncates: a value past `u32::MAX` becomes `Arg::Over`,
//! which `Launch::run` refuses by kernel name before anything is enqueued.

use super::rt::Arg;
use crate::core::error::{Error, Result};

/// Threads per block of a one-dimensional launch.
pub(crate) const BLOCK: u32 = 256;

/// Grid cap of the grid-stride launchers that stop at 2^16 blocks.
pub(crate) const MAX_BLOCKS: u64 = 1 << 16;

/// Blocks of a grid-stride launch over `total` elements: at least 1, at most `max_blocks`.
pub(crate) fn blocks_1d(total: u64, block: u32, max_blocks: u64) -> u32 {
    total.div_ceil(u64::from(block)).clamp(1, max_blocks) as u32
}

/// The grid of a grid-stride launch over `total` elements with [`BLOCK`] threads, capped at 2^20
/// blocks (the kernel strides over the rest).
pub(crate) fn grid_stride(total: usize) -> (u32, u32) {
    (blocks_1d(total as u64, BLOCK, 1 << 20), 1)
}

/// `bytes` rounded up to the 256-byte alignment of a workspace region.
pub(crate) fn aligned(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

/// Blocks of an unchecked one-thread-per-element launch over `n` elements (none for `n == 0`); the
/// checked grid is [`grid_checked`], the clamped ones the grid-stride launchers'.
pub(crate) fn grid_1to1(n: usize) -> u32 {
    n.div_ceil(BLOCK as usize) as u32
}

/// Blocks along x of a one-thread-per-element launch over `n` elements, refusing a grid past
/// `u32::MAX` blocks. `n == 0` gives 0 blocks: `Launch::run` is the one place that launches at
/// least one block, and every such kernel guards `i < n`.
pub(crate) fn grid_checked(n: usize) -> Result<(u32, u32)> {
    u32::try_from(n.div_ceil(BLOCK as usize))
        .map(|b| (b, 1))
        .map_err(|_| Error::Unsupported(format!("{n} elements exceed one launch")))
}

/// `grid_1to1(n)` blocks along x of a one-row launch.
pub(crate) fn grid_1d(n: usize) -> (u32, u32) {
    (grid_1to1(n), 1)
}

/// A `u32` kernel argument, or `Arg::Over` when `v` does not fit.
pub(crate) fn u(v: usize) -> Arg {
    u32::try_from(v).map_or(Arg::Over(v as u64), Arg::U)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_thread_per_element_grid_table() {
        let table = [
            (0, 0),
            (1, 1),
            (255, 1),
            (256, 1),
            (257, 2),
            (1 << 24, 65536),
        ];
        for (n, g) in table {
            assert_eq!(grid_1to1(n), g, "n={n}");
            assert_eq!(grid_1d(n), (g, 1), "n={n}");
        }
    }

    #[test]
    fn checked_grid_matches_the_unchecked_one_and_refuses_overflow() {
        for n in [0, 1, 255, 256, 257, 1 << 24] {
            assert_eq!(grid_checked(n).unwrap(), grid_1d(n), "n={n}");
        }
        let fits = u32::MAX as usize * BLOCK as usize;
        assert_eq!(grid_checked(fits).unwrap(), (u32::MAX, 1));
        assert!(grid_checked(fits + 1).is_err());
    }

    #[test]
    fn blocks_1d_clamps_to_one_and_the_cap() {
        let cap = MAX_BLOCKS;
        let b = u64::from(BLOCK);
        let past = cap * b + 1;
        let table = [
            (0, 1),
            (1, 1),
            (b, 1),
            (b + 1, 2),
            (cap * b, cap as u32),
            (past, cap as u32),
            (u64::MAX, cap as u32),
        ];
        for (total, want) in table {
            assert_eq!(blocks_1d(total, BLOCK, cap), want, "total={total}");
        }
        assert_eq!(blocks_1d(1 << 40, BLOCK, 1 << 20), 1 << 20);
    }

    #[test]
    fn u_refuses_rather_than_truncates() {
        assert!(matches!(u(7), Arg::U(7)));
        assert!(matches!(u(u32::MAX as usize), Arg::U(u32::MAX)));
        assert!(matches!(u(u32::MAX as usize + 2), Arg::Over(v) if v == u32::MAX as u64 + 2));
        assert_eq!(
            (aligned(0), aligned(1), aligned(256), aligned(257)),
            (0, 256, 256, 512)
        );
    }
}
