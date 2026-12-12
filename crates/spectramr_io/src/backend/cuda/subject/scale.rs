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
