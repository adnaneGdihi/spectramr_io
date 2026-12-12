//! The launch helpers every CUDA launcher shares: the default block, the workspace alignment and
//! the `u32` kernel argument. `u` never truncates: a value past `u32::MAX` becomes `Arg::Over`,
//! which `Launch::run` refuses by kernel name before anything is enqueued.

use super::rt::Arg;

/// Threads per block of a one-dimensional launch.
pub(crate) const BLOCK: u32 = 256;

/// `bytes` rounded up to the 256-byte alignment of a workspace region.
pub(crate) fn aligned(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

/// A `u32` kernel argument, or `Arg::Over` when `v` does not fit.
pub(crate) fn u(v: usize) -> Arg {
    u32::try_from(v).map_or(Arg::Over(v as u64), Arg::U)
}

#[cfg(test)]
mod tests {
    use super::*;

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
