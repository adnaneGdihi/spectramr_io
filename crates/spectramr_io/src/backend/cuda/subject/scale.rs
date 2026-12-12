//! The body of `FixedScale` (`transforms::device::fixed_scale`): one elementwise launch per key.

use super::{Buffers, Dev, SizeCtx};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, input};

pub(super) fn bytes(_: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(0)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    for (j, key) in p.reads.iter().enumerate() {
        let n: usize = input(call, key)?.shape.iter().product();
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::D(p.params[0]),
            Arg::U(p.params[1] as u32),
            Arg::L(n as u64),
        ];
        dev.run("fs_scale", n, &mut a)?;
    }
    Ok(())
}

/// `runtime/half.cuh`'s `d2h_torch` of `n` float64 at `x` into float16 bits at `out` (parity
/// builds: the test against the host's `F16::from_f64`).
#[cfg(feature = "parity")]
pub fn half_d2h((ordinal, stream): (i32, u64), (x, out): (u64, u64), n: usize) -> Result<()> {
    use crate::backend::cuda::runtime::common::BLOCK;
    use crate::backend::cuda::runtime::rt::Launch;
    let l = Launch::new(&super::MODULE, ordinal, stream)?;
    let blocks = u32::try_from(n.div_ceil(BLOCK as usize)).unwrap_or(u32::MAX);
    let mut a = [Arg::P(x), Arg::P(out), Arg::L(n as u64)];
    l.run("hf_d2h", (blocks, 1), BLOCK, &mut a)
}
