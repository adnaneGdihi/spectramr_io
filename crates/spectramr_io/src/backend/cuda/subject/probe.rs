//! Parity probes of the shared device helpers (`probe.cu`): each runs one helper over `n` values
//! so a test can hold it bitwise to its host twin.

use super::MODULE;
use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};

/// `(kernel, input bytes per value, output bytes per value)`.
pub const PROBES: [(&str, usize, usize); 3] =
    [("hf_d2h", 8, 2), ("hy_f32", 8, 4), ("hy_f64", 16, 8)];

/// Probe `name` over `n` values at `x` into `out` on `ordinal`'s `stream`.
pub fn probe(
    name: &str,
    (ordinal, stream): (i32, u64),
    (x, out): (u64, u64),
    n: usize,
) -> Result<()> {
    if !PROBES.iter().any(|(k, _, _)| *k == name) {
        return Err(Error::Value(format!("no device probe {name:?}")));
    }
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let blocks = u32::try_from(n.div_ceil(BLOCK as usize)).unwrap_or(u32::MAX);
    let mut a = [Arg::P(x), Arg::P(out), Arg::L(n as u64)];
    l.run(name, (blocks, 1), BLOCK, &mut a)
}
