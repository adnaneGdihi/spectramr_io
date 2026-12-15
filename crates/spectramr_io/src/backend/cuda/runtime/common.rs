//! The launch helpers every CUDA launcher shares: the default block, the workspace alignment and
//! the `u32` kernel argument. `u` never truncates: a value past `u32::MAX` becomes `Arg::Over`,
//! which `Launch::run` refuses by kernel name before anything is enqueued.

use super::rt::Arg;
use crate::core::error::{Error, Result};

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

/// A `u32` kernel argument that refuses eagerly with `Error::Value` naming `what`. Unlike `u`, which
/// defers the refusal to launch (`Arg::Over`), the caller sees the error before any kernel is built.
pub(crate) fn u_named(v: usize, what: &str) -> Result<Arg> {
    u32::try_from(v).map(Arg::U).map_err(|_| {
        Error::Value(format!(
            "{what} = {v} exceeds the device kernel's u32 range"
        ))
    })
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

    #[test]
    fn u_named_refuses_eagerly_with_the_name() {
        assert!(matches!(u_named(7, "x"), Ok(Arg::U(7))));
        let big = u32::MAX as usize + 2;
        assert!(matches!(
            u_named(big, "n"),
            Err(Error::Value(m)) if m == "n = 4294967297 exceeds the device kernel's u32 range"
        ));
    }
}
