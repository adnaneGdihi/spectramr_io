//! Stages whose outputs are copies of one read (`_KSpaceToInputTransform`).

use super::{Buffers, Dev, SizeCtx};
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, input};

pub(super) fn bytes(_: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(0)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let Some(key) = p.reads.first() else {
        return Ok(());
    };
    let t = input(call, key)?;
    let n = t.shape.iter().product::<usize>() * t.dtype.size();
    for &out in bufs.outputs {
        dev.l.copy(out, bufs.inputs[0], n)?;
    }
    Ok(())
}
