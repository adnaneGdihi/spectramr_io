//! The body of `B0FromEcho` (`transforms::device::b0`): the layouts uploaded, one launch, and the
//! identity affines uploaded into their output.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.outputs.is_empty() {
        return Ok(());
    }
    let b = batch(call)?;
    let bad = || Error::Value("malformed B0FromEcho plan".into());
    let [div, hw, n, code, at] = p.params[..] else {
        return Err(bad());
    };
    let at = at as usize;
    dev.l
        .upload(dev.at(0), p.tables.get(..at).ok_or_else(bad)?)?;
    dev.l
        .upload(bufs.outputs[1], p.tables.get(at..).ok_or_else(bad)?)?;
    let tag = ["b0_map_f", "b0_map_d", "b0_map_h"][code as usize];
    let total = hw as usize * b;
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.outputs[0]),
        Arg::P(dev.at(0)),
        Arg::U(n as u32),
        Arg::L(hw as u64),
        Arg::F(div as f32),
        u(b),
    ];
    dev.run(tag, total, &mut a)
}
