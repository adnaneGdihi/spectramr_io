//! The body of `DoubleAngleB1` (`transforms::device::double_angle`): one launch over the batch's
//! pixels, each item's flip stride from the uploaded table.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, input};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let Some(key) = p.reads.first() else {
        return Ok(());
    };
    let x = input(call, key)?;
    let plane: usize = x.shape[2..].iter().product();
    let n = x.shape[0] * plane;
    if n == 0 {
        return Ok(());
    }
    let strides = dev.at(0);
    dev.l.upload(strides, &p.tables)?;
    let name = if x.dtype == DType::F64 {
        "b1_f8"
    } else {
        "b1_f4"
    };
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.outputs[0]),
        Arg::P(strides),
        Arg::L(x.shape[1] as u64),
        Arg::L(plane as u64),
        Arg::D(p.params[0]),
        Arg::D(p.params[1]),
        Arg::L(n as u64),
    ];
    dev.run(name, n, &mut a)
}
